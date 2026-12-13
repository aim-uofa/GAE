#!/usr/bin/env python3
"""Evaluate Frozen GAE vs `VLM + IK` and `w/o APPF` across Paper Ablations (Sections 5-6).

Runs reproducible batched closed-loop benchmarks covering:
  1. Cluttered obstacle avoidance (Frozen GAE vs w/o APPF vs VLM + IK)
  2. Novel unseen camera viewpoints (`front`, `left_novel`, `right_novel`, `high_novel`)
  3. Depth estimation noise robustness (0 cm, 1 cm, 10 cm, 50 cm — Table 7)
  4. B-spline vs Linear trajectory interpolation (Table 10)
  5. Full Appendix Table 6 geometric trajectory metrics (DTW, Frechet, Hausdorff, Cover F1, LCSS)
  6. Supports Receding-Horizon execution (`exec_steps=1..4`) + Temporal Action Ensembling
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from gae.eval.metrics import compute_trajectory_metrics
from gae.interface.spline import sample_guidance_poses
from gae.policy.diffusion_policy import GAEDiffusionPolicy
from gae.policy.ik_baseline import VLMIKBaseline
from gae.policy.temporal_ensemble import TemporalActionEnsembler
from gae.sim.tabletop_env import TabletopGAEEnv, TaskEpisode
from gae.training.appf_trainer import load_gae_checkpoint
from gae.vlm.planner import OracleVLMPlanner


def rollout_batch(
    env: TabletopGAEEnv,
    episodes: list[TaskEpisode],
    camera_name: str,
    policy: Optional[GAEDiffusionPolicy],
    ik_baseline: Optional[VLMIKBaseline],
    depth_noise_m: float = 0.0,
    interpolation: str = "bspline",
    seed: int = 0,
    action_chunk: int = 8,
    exec_steps: int = 1,
    temporal_ensemble: bool = True,
    ensemble_decay: float = 0.5,
    num_steps: int = 40,
) -> list[dict]:
    """Batched receding-horizon closed-loop evaluation across `episodes`."""
    B = len(episodes)
    cam = env.cameras[camera_name]

    vlm_trajs = []
    pcds = []
    for i, ep in enumerate(episodes):
        vlm = OracleVLMPlanner(pixel_noise_std=4.0, depth_noise_max=depth_noise_m, seed=seed + i)
        plan = vlm.plan_from_keypoints(
            gt_waypoints_base=ep.vlm_waypoints,
            target_quat=ep.target_quat,
            gripper_states=ep.vlm_grippers,
            intrinsics=cam.intrinsics,
            img_w=cam.width,
            img_h=cam.height,
            cam_to_base=cam.cam_to_base,
        )
        vlm_trajs.append(
            plan.to_base_trajectory(
                intrinsics=cam.intrinsics,
                img_w=cam.width,
                img_h=cam.height,
                cam_to_base=cam.cam_to_base,
                num_steps=num_steps,
                interpolation=interpolation,
            )["poses"]
        )
        pcds.append(
            env.sample_scene_pointcloud(ep, num_points=512, depth_noise_max=depth_noise_m, seed=seed + 5000 + i)
        )

    states = np.stack([ep.expert_poses[0].copy() for ep in episodes], axis=0)  # (B, 8)
    executed = [[states[i].copy()] for i in range(B)]
    pcd_batch = np.stack(pcds, axis=0)  # (B, 512, 3)

    if policy is not None:
        dev = next(policy.parameters()).device
        pc_t = torch.from_numpy(pcd_batch).to(dev)
        torch.manual_seed(seed)

    ensembler = (
        TemporalActionEnsembler(action_chunk=action_chunk, action_dim=8, decay=ensemble_decay, batch_size=B)
        if (policy is not None and temporal_ensemble and exec_steps == 1)
        else None
    )

    step = 0
    while step < num_steps - 1:
        pg_batch = np.stack(
            [sample_guidance_poses(vlm_trajs[i], current_step=step, stride=action_chunk) for i in range(B)],
            axis=0,
        )
        if policy is not None:
            s_t = torch.from_numpy(states).to(dev)
            g_t = torch.from_numpy(pg_batch).to(dev)
            chunks = policy.predict_action(s_t, g_t, pc_t).cpu().numpy()  # (B, 8, 8)
        else:
            assert ik_baseline is not None
            chunks = np.stack([ik_baseline.predict_action(states[i], pg_batch[i]) for i in range(B)], axis=0)

        if ensembler is not None:
            states = ensembler.update(chunks, step=step)
            for i in range(B):
                executed[i].append(states[i].copy())
            step += 1
        else:
            n_exec = min(exec_steps, num_steps - 1 - step)
            for j in range(n_exec):
                states = chunks[:, j, :].copy()
                for i in range(B):
                    executed[i].append(states[i].copy())
            step += n_exec

    results = []
    for i, ep in enumerate(episodes):
        exec_arr = np.asarray(executed[i], dtype=np.float32)
        eval_res = env.evaluate_rollout(exec_arr, ep)
        eval_res.update(compute_trajectory_metrics(exec_arr[:, :3], ep.expert_poses[:, :3], cover_eps=0.04))
        results.append(eval_res)
    return results


def aggregate_results(results: list[dict]) -> dict[str, float]:
    keys = [
        "success", "grasped", "placed", "collided",
        "min_obj_dist", "final_goal_dist",
        "cover_f1", "dtw", "frechet", "hausdorff", "mean_orth_dist", "lcss_sim",
    ]
    return {k: round(float(np.mean([float(r[k]) for r in results])), 4) for k in keys}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Frozen GAE vs VLM+IK & w/o APPF.")
    parser.add_argument("--appf-ckpt", type=Path, default=Path("outputs/gae_appf/gae_appf_frozen.pt"))
    parser.add_argument("--wo-appf-ckpt", type=Path, default=Path("outputs/gae_appf/gae_wo_appf.pt"))
    parser.add_argument("--num-episodes", type=int, default=40)
    parser.add_argument("--exec-steps", type=int, default=1)
    parser.add_argument("--no-temporal-ensemble", action="store_true")
    parser.add_argument("--ensemble-decay", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-json", type=Path, default=Path("outputs/gae_appf/benchmark_results.json"))
    args = parser.parse_args()

    gae_appf, _ = load_gae_checkpoint(args.appf_ckpt, device=args.device)
    gae_wo = load_gae_checkpoint(args.wo_appf_ckpt, device=args.device)[0] if args.wo_appf_ckpt.exists() else None
    ik = VLMIKBaseline(action_chunk=8)
    use_te = not args.no_temporal_ensemble

    env = TabletopGAEEnv(seed=args.seed)
    episodes = [env.sample_episode(num_steps=40, cluttered=True) for _ in range(args.num_episodes)]

    report: dict = {
        "eval_config": {
            "num_episodes": args.num_episodes,
            "exec_steps": args.exec_steps,
            "temporal_ensemble": use_te,
            "ensemble_decay": args.ensemble_decay,
        }
    }

    # 1) Depth Noise Robustness Ablation (Table 7: 0 cm, 1 cm, 10 cm, 50 cm)
    print("\n=== 1. Depth Estimation Noise Robustness (Table 7) ===", flush=True)
    depth_table = {}
    for noise_cm in (0, 1, 10, 50):
        noise_m = noise_cm / 100.0
        res_ik = rollout_batch(
            env, episodes, "front", None, ik, depth_noise_m=noise_m, seed=args.seed, exec_steps=4, temporal_ensemble=False
        )
        res_gae = rollout_batch(
            env, episodes, "front", gae_appf, None, depth_noise_m=noise_m, seed=args.seed,
            exec_steps=args.exec_steps, temporal_ensemble=use_te, ensemble_decay=args.ensemble_decay,
        )
        row = {"VLM+IK": aggregate_results(res_ik), "VLM+GAE (APPF)": aggregate_results(res_gae)}
        if gae_wo is not None:
            res_wo = rollout_batch(
                env, episodes, "front", gae_wo, None, depth_noise_m=noise_m, seed=args.seed,
                exec_steps=args.exec_steps, temporal_ensemble=use_te, ensemble_decay=args.ensemble_decay,
            )
            row["VLM+GAE (w/o APPF)"] = aggregate_results(res_wo)
        depth_table[f"{noise_cm}cm"] = row

        wo_str = (
            f" | w/o APPF SR={row['VLM+GAE (w/o APPF)']['success']*100:5.1f}%"
            f" (Coll={row['VLM+GAE (w/o APPF)']['collided']*100:5.1f}%, Goal={row['VLM+GAE (w/o APPF)']['final_goal_dist']*100:4.2f}cm)"
            if gae_wo is not None
            else ""
        )
        g_row = row["VLM+GAE (APPF)"]
        print(
            f"  Noise {noise_cm:2d}cm | VLM+IK SR={row['VLM+IK']['success']*100:5.1f}% (Coll={row['VLM+IK']['collided']*100:5.1f}%) "
            f"| Frozen GAE SR={g_row['success']*100:5.1f}% (Grasp={g_row['grasped']*100:5.1f}%, Place={g_row['placed']*100:5.1f}%, "
            f"Coll={g_row['collided']*100:5.1f}%, Goal={g_row['final_goal_dist']*100:4.2f}cm){wo_str}",
            flush=True,
        )
    report["depth_noise_ablation"] = depth_table

    # 2) Novel Unseen Camera Viewpoint Generalization (Section 5)
    print("\n=== 2. Novel Camera Viewpoint Generalization (Zero-Shot Frozen GAE) ===", flush=True)
    view_table = {}
    for cam_name in ("front", "left_novel", "right_novel", "high_novel"):
        res_gae = rollout_batch(
            env, episodes, cam_name, gae_appf, None, depth_noise_m=0.01, seed=args.seed,
            exec_steps=args.exec_steps, temporal_ensemble=use_te, ensemble_decay=args.ensemble_decay,
        )
        view_table[cam_name] = aggregate_results(res_gae)
        print(
            f"  View {cam_name:11s} | SR={view_table[cam_name]['success']*100:5.1f}% "
            f"| Coll={view_table[cam_name]['collided']*100:5.1f}% "
            f"| Goal={view_table[cam_name]['final_goal_dist']*100:4.2f}cm "
            f"| Cover-F1={view_table[cam_name]['cover_f1']:.3f} | DTW={view_table[cam_name]['dtw']:.4f}",
            flush=True,
        )
    report["novel_viewpoint_generalization"] = view_table

    # 3) B-Spline vs Linear Interpolation (Table 10)
    print("\n=== 3. Interpolation Ablation: B-Spline vs Linear (Table 10) ===", flush=True)
    interp_table = {}
    for method in ("bspline", "linear"):
        res_m = rollout_batch(
            env, episodes, "front", gae_appf, None, depth_noise_m=0.01, interpolation=method, seed=args.seed,
            exec_steps=args.exec_steps, temporal_ensemble=use_te, ensemble_decay=args.ensemble_decay,
        )
        interp_table[method] = aggregate_results(res_m)
        print(
            f"  {method:8s} | SR={interp_table[method]['success']*100:5.1f}% "
            f"| Cover-F1={interp_table[method]['cover_f1']:.3f} | MeanOrth={interp_table[method]['mean_orth_dist']:.4f}",
            flush=True,
        )
    report["interpolation_ablation"] = interp_table

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark report -> {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
