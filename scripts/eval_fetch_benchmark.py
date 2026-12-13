#!/usr/bin/env python3
"""Fast Batched Evaluation of Single Frozen Multi-Task GAE vs `w/o APPF` vs `VLM + IK` on Real MuJoCo Fetch."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
import torch

from gae.interface.spline import sample_guidance_poses
from gae.policy.diffusion_policy import GAEDiffusionPolicy
from gae.policy.ik_baseline import VLMIKBaseline
from gae.policy.temporal_ensemble import TemporalActionEnsembler
from gae.sim.mujoco_fetch_env import (
    FETCH_TASKS,
    build_fetch_vlm_plan,
    extract_fetch_pointcloud,
    extract_fetch_state_8d,
    pose_8d_to_fetch_action,
)
from gae.training.appf_trainer import load_gae_checkpoint


def evaluate_fetch_task_batched(
    task_id: str,
    policy: Optional[GAEDiffusionPolicy],
    ik_baseline: Optional[VLMIKBaseline],
    num_episodes: int = 40,
    noise_m: float = 0.0,
    max_steps: int = 50,
    action_chunk: int = 8,
    temporal_ensemble: bool = True,
    ensemble_decay: float = 0.5,
    kp: float = 12.0,
    seed: int = 2026,
) -> dict[str, float]:
    """Run all `num_episodes` MuJoCo Fetch envs in lockstep with a single batched GPU inference call per step."""
    envs = [gym.make(task_id, max_episode_steps=max_steps) for _ in range(num_episodes)]
    dev = next(policy.parameters()).device if policy is not None else None

    obs_list = []
    vlm_trajs = []
    for i, env in enumerate(envs):
        ep_seed = seed + i * 17
        obs, _ = env.reset(seed=ep_seed)
        obs_list.append(obs)
        vlm_trajs.append(build_fetch_vlm_plan(obs, task_id, num_steps=max_steps, noise_m=noise_m, seed=ep_seed + 999))

    ensembler = (
        TemporalActionEnsembler(action_chunk=action_chunk, action_dim=8, decay=ensemble_decay, batch_size=num_episodes)
        if (policy is not None and temporal_ensemble)
        else None
    )
    if policy is not None:
        torch.manual_seed(seed)

    is_succ = np.zeros(num_episodes, dtype=bool)
    done_mask = np.zeros(num_episodes, dtype=bool)

    g_horizon = policy.cfg.guidance_horizon if policy is not None else 1
    for t in range(max_steps):
        states = np.stack([extract_fetch_state_8d(obs_list[i], task_id) for i in range(num_episodes)], axis=0)
        if g_horizon == 4:
            pgs = np.stack(
                [np.asarray(vlm_trajs[i][[min(t + o, len(vlm_trajs[i]) - 1) for o in (2, 4, 8, 16)]], dtype=np.float32) for i in range(num_episodes)],
                axis=0,
            )
        else:
            pgs = np.stack(
                [sample_guidance_poses(vlm_trajs[i], current_step=min(t, len(vlm_trajs[i]) - 1), stride=action_chunk, num_guidance=g_horizon) for i in range(num_episodes)],
                axis=0,
            )

        if policy is not None:
            pcds = np.stack(
                [extract_fetch_pointcloud(obs_list[i], task_id, num_points=512, seed=(seed + i * 17) * 100 + t) for i in range(num_episodes)],
                axis=0,
            )
            with torch.no_grad():
                chunks = policy.predict_action(
                    torch.from_numpy(states).to(dev),
                    torch.from_numpy(pgs).to(dev),
                    torch.from_numpy(pcds).to(dev),
                ).cpu().numpy()  # (B, 8, 8)
            targets = ensembler.update(chunks, step=t) if ensembler is not None else chunks[:, 0, :]
            # Keep discrete gripper transition crisp (un-blurred by multi-step temporal averaging)
            targets[:, 7] = chunks[:, 0, 7]
        else:
            assert ik_baseline is not None
            # Direct VLM+IK tracks the next waypoint along the VLM B-spline without pointcloud refinement
            targets = np.stack([vlm_trajs[i][min(t + 1, len(vlm_trajs[i]) - 1)] for i in range(num_episodes)], axis=0)

        for i, env in enumerate(envs):
            if done_mask[i]:
                continue
            act4 = pose_8d_to_fetch_action(targets[i], states[i, :3], kp=kp)
            obs, _, terminated, truncated, info = env.step(act4)
            obs_list[i] = obs
            if float(info.get("is_success", 0.0)) > 0.5:
                is_succ[i] = True
            if terminated or truncated:
                done_mask[i] = True

    final_dists = [float(np.linalg.norm(obs_list[i]["achieved_goal"] - obs_list[i]["desired_goal"])) for i in range(num_episodes)]
    for env in envs:
        env.close()

    return {
        "success": round(float(is_succ.mean()), 4),
        "mean_final_dist_cm": round(float(np.mean(final_dists)) * 100.0, 2),
    }


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Fast Batched Benchmark of Frozen Multi-Task GAE on Real MuJoCo Fetch.")
    parser.add_argument("--appf-ckpt", type=Path, default=Path("outputs/fetch_gae_full/fetch_gae_appf_frozen.pt"))
    parser.add_argument("--wo-appf-ckpt", type=Path, default=Path("outputs/fetch_gae_full/fetch_gae_wo_appf.pt"))
    parser.add_argument("--num-episodes", type=int, default=40)
    parser.add_argument("--ensemble-decay", type=float, default=0.5)
    parser.add_argument("--kp", type=float, default=20.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-json", type=Path, default=Path("outputs/fetch_gae_full/fetch_benchmark.json"))
    args = parser.parse_args()

    gae_appf, _ = load_gae_checkpoint(args.appf_ckpt, device=args.device)
    gae_wo = load_gae_checkpoint(args.wo_appf_ckpt, device=args.device)[0] if args.wo_appf_ckpt.exists() else None
    ik = VLMIKBaseline(action_chunk=8)

    report: dict = {}
    for task_id in FETCH_TASKS:
        print(f"\n=== {task_id} ({args.num_episodes} eps/setting) ===", flush=True)
        task_res = {}
        for noise_cm in (0, 5, 10):
            noise_m = noise_cm / 100.0
            r_ik = evaluate_fetch_task_batched(task_id, None, ik, args.num_episodes, noise_m, kp=args.kp, seed=args.seed)
            r_appf = evaluate_fetch_task_batched(
                task_id, gae_appf, None, args.num_episodes, noise_m, ensemble_decay=args.ensemble_decay, kp=args.kp, seed=args.seed
            )
            row = {"VLM+IK": r_ik, "Frozen GAE (APPF)": r_appf}
            wo_str = ""
            if gae_wo is not None:
                r_wo = evaluate_fetch_task_batched(
                    task_id, gae_wo, None, args.num_episodes, noise_m, ensemble_decay=args.ensemble_decay, kp=args.kp, seed=args.seed
                )
                row["w/o APPF"] = r_wo
                wo_str = f" | w/o APPF={r_wo['success']*100:5.1f}% ({r_wo['mean_final_dist_cm']:4.2f}cm)"
            task_res[f"{noise_cm}cm"] = row
            print(
                f"  Noise {noise_cm:2d}cm | VLM+IK={r_ik['success']*100:5.1f}% ({r_ik['mean_final_dist_cm']:4.2f}cm) "
                f"| Frozen GAE={r_appf['success']*100:5.1f}% ({r_appf['mean_final_dist_cm']:4.2f}cm){wo_str}",
                flush=True,
            )
        report[task_id] = task_res

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Fetch benchmark -> {args.output_json} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
