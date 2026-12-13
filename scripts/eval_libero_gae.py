#!/usr/bin/env python3
"""Evaluate Universal Frozen GAE Action Expert across ALL 4 LIBERO Suites (40 Tasks).

Supports:
  - Parallel multi-worker evaluation across all 10 tasks per suite (fast!)
  - Held-out test demos (demos 40..49, NEVER seen during training) with controlled VLM
    3D/depth noise (0 / 2 / 5 / 10 cm) to cleanly measure GAE generalization & APPF gains
  - Stage 1 (pointcloud-masked) vs Stage 2 APPF Frozen GAE vs `w/o APPF` ablation
  - Receding-horizon execution (`exec_steps=1..4`) with optional `TemporalActionEnsembler`
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from gae.policy.temporal_ensemble import TemporalActionEnsembler
from gae.sim.libero_env import (
    LIBERO_SUITES,
    ProgressTrackedSplineGuide,
    build_libero_bspline_from_demo,
    demo_to_virtual_se3_targets,
    extract_libero_pointcloud,
    extract_libero_pointcloud_ondemand,
    extract_libero_state_8d,
    extract_libero_state_8d_from_h5,
    find_libero_hdf5,
    sample_multistep_guidance,
    virtual_se3_to_libero_osc,
)
from gae.interface.spline import sample_guidance_poses
from gae.training.appf_trainer import load_gae_checkpoint


def _get_free_scene_bodies(sim) -> dict[int, np.ndarray]:
    """Identify movable free-joint scene bodies (`mjJNT_FREE == 0`, zero task-name hardcoding)."""
    out: dict[int, np.ndarray] = {}
    for j in range(sim.model.njnt):
        if int(sim.model.jnt_type[j]) == 0:
            bid = int(sim.model.jnt_bodyid[j])
            out[bid] = sim.data.body_xpos[bid].copy()
    return out


def _build_section32_recovery_traj(
    cur_ee: np.ndarray,
    base_traj: np.ndarray,
    init_bodies: dict[int, np.ndarray],
    live_bodies: dict[int, np.ndarray],
    grasp_t: int,
    target_bid: int | None,
) -> np.ndarray:
    """Section 3.2 Online Replanning: retract, shift grasp waypoints by live free-body delta, splice smoothly."""
    dp = np.zeros(3, dtype=np.float32)
    if target_bid is not None and target_bid in live_bodies and target_bid in init_bodies:
        dp = np.clip(live_bodies[target_bid] - init_bodies[target_bid], -0.12, 0.12).astype(np.float32)
    start_idx = max(0, grasp_t - 18)
    shifted = base_traj[start_idx:].copy()
    g_rel = grasp_t - start_idx
    end_shift = min(len(shifted), g_rel + 24)
    shifted[: g_rel + 8, :3] += dp[None, :]
    if end_shift > g_rel + 8:
        ramp = np.linspace(1.0, 0.0, end_shift - (g_rel + 8), dtype=np.float32)[:, None]
        shifted[g_rel + 8 : end_shift, :3] += ramp * dp[None, :]

    p_up = cur_ee.copy()
    p_up[2] = max(cur_ee[2] + 0.10, shifted[0, 2] + 0.06)
    p_up[7] = 0.0
    p_above = shifted[0].copy()
    p_above[2] = max(p_above[2] + 0.06, p_up[2])
    p_above[7] = 0.0
    bridge = np.zeros((18, 8), dtype=np.float32)
    for k in range(18):
        if k < 6:
            a = (k + 1) / 6.0
            bridge[k] = (1.0 - a) * cur_ee + a * p_up
            bridge[k, 3:7] = cur_ee[3:7]
            bridge[k, 7] = 0.0
        elif k < 12:
            a = (k - 5) / 6.0
            bridge[k] = (1.0 - a) * p_up + a * p_above
            bridge[k, 3:7] = shifted[0, 3:7]
            bridge[k, 7] = 0.0
        else:
            a = (k - 11) / 6.0
            bridge[k] = (1.0 - a) * p_above + a * shifted[0]
            bridge[k, 3:7] = shifted[0, 3:7]
            bridge[k, 7] = 0.0
    return np.concatenate([bridge, shifted], axis=0)


def _eval_task_worker(job: tuple) -> dict:
    """Evaluate a single LIBERO task on held-out demos 40..49 in its own OSMesa + CUDA worker."""
    os.environ["MUJOCO_GL"] = "osmesa"
    (
        suite_name,
        task_id,
        ckpt_path_str,
        dataset_root_str,
        num_episodes,
        noise_m,
        exec_steps,
        temporal_ensemble,
        ensemble_decay,
        mask_pointcloud,
        num_waypoints,
        guide_mode,
        interpolation,
        guidance_source,
        precision_mode,
        curvature_rdp,
        closed_loop_replan,
        num_samples,
        device_str,
        seed,
    ) = job

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    policy, _ = load_gae_checkpoint(ckpt_path_str, device=device_str)
    dev = next(policy.parameters()).device
    if precision_mode == "int8":
        from gae.deploy.quant_engine import quantize_policy_int8

        policy = quantize_policy_int8(policy)
    elif precision_mode == "bf16" and dev.type == "cuda":
        policy = policy.to(torch.bfloat16)
        for bn in ("betas", "alphas", "alphas_cumprod", "sqrt_alphas_cumprod", "sqrt_one_minus_alphas_cumprod", "act_mean", "act_std", "state_mean", "state_std"):
            if hasattr(policy, bn):
                setattr(policy, bn, getattr(policy, bn).float())
    g_horizon = policy.cfg.guidance_horizon
    is_se3 = policy.cfg.action_dim == 8

    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    h5_path = find_libero_hdf5(suite_name, task.name, Path(dataset_root_str))

    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=128,
        camera_widths=128,
        camera_depths=not mask_pointcloud,
        use_camera_obs=False,
        has_offscreen_renderer=not mask_pointcloud,
    )

    successes = 0
    steps_list = []

    with h5py.File(h5_path, "r") as f:
        demo_keys = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[-1]))
        # Strictly held-out test demos: 40..49 (NEVER used in Stage 1 or Stage 2 training!)
        test_keys = demo_keys[40 : 40 + num_episodes]

        for ep_i, dk in enumerate(test_keys):
            ep_seed = seed + task_id * 100 + ep_i
            d = f["data"][dk]
            init_state = d["states"][0]
            demo_states = extract_libero_state_8d_from_h5(d)
            demo_actions = np.asarray(d["actions"][:], dtype=np.float32)
            T_demo = min(len(demo_states), len(demo_actions))
            demo_states = demo_states[:T_demo]
            demo_actions = demo_actions[:T_demo]
            max_steps = max(int(T_demo * 1.65) + 80, 680)

            if guidance_source == "se3_targets":
                src_traj = demo_to_virtual_se3_targets(demo_states, demo_actions)
                if num_waypoints > 0:
                    nwp = num_waypoints
                elif curvature_rdp:
                    nwp = max(32, min(T_demo // 4, 72))
                else:
                    nwp = max(20, min(T_demo // 6, 48))
            else:
                src_traj = demo_states
                nwp = num_waypoints
            vlm_traj, _, _ = build_libero_bspline_from_demo(
                src_traj, num_waypoints=nwp, noise_m=noise_m, interpolation=interpolation, seed=ep_seed + 777, curvature_rdp=curvature_rdp
            )
            guide = ProgressTrackedSplineGuide(vlm_traj, stride=8, guidance_horizon=g_horizon)
            ensembler = (
                TemporalActionEnsembler(action_chunk=8, action_dim=policy.cfg.action_dim, decay=ensemble_decay)
                if (temporal_ensemble and exec_steps == 1)
                else None
            )

            env.seed(ep_seed)
            env.reset()
            obs = env.set_init_state(init_state)
            # Standard LIBERO settle steps (10 no-op steps for objects to rest on table)
            for _ in range(10):
                obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

            torch.manual_seed(ep_seed)
            done = False
            ep_steps = 0
            pending_actions: list[np.ndarray] = []

            init_bodies = _get_free_scene_bodies(env.sim) if closed_loop_replan else {}
            ch_pts = np.where((vlm_traj[:-1, 7] < 0.5) & (vlm_traj[1:, 7] >= 0.5))[0]
            # Filter out tiny spurious flickers (< 15 steps apart) to obtain distinct multi-stage grasp phases
            grasp_phases: list[tuple[int, int | None]] = []
            if closed_loop_replan:
                raw_gs = [int(c + 1) for c in ch_pts] if len(ch_pts) > 0 else [len(vlm_traj) // 3]
                filtered_gs: list[int] = []
                for g_i in raw_gs:
                    if not filtered_gs or (g_i - filtered_gs[-1]) >= 25:
                        filtered_gs.append(g_i)
                used_bids: set[int] = set()
                for g_i in filtered_gs:
                    g_pos = vlm_traj[g_i, :3]
                    best_d, best_bid = 0.22, None
                    for bid, bpos in init_bodies.items():
                        dist = float(np.linalg.norm(bpos - g_pos))
                        if dist < best_d and (bid not in used_bids or len(init_bodies) == 1):
                            best_d, best_bid = dist, bid
                    if best_bid is not None:
                        used_bids.add(best_bid)
                    grasp_phases.append((g_i, best_bid))

            active_traj = vlm_traj
            replan_count = 0
            local_t = 0

            for step_i in range(max_steps):
                if closed_loop_replan and local_t >= len(active_traj) + 12 and replan_count < 3:
                    replan_count += 1
                    live_bodies = _get_free_scene_bodies(env.sim)
                    # Multi-stage Section 3.2 replanning: select the first grasp phase whose object has NOT
                    # yet been transported away (> 8 cm) so already-completed sub-tasks are never disturbed!
                    sel_g, sel_bid = grasp_phases[-1] if grasp_phases else (len(vlm_traj) // 3, None)
                    for g_i, bid in grasp_phases:
                        if bid is None:
                            sel_g, sel_bid = g_i, bid
                            break
                        disp = float(np.linalg.norm(live_bodies.get(bid, init_bodies[bid])[:2] - init_bodies[bid][:2]))
                        if disp < 0.08:
                            sel_g, sel_bid = g_i, bid
                            break
                    active_traj = _build_section32_recovery_traj(
                        extract_libero_state_8d(obs), vlm_traj, init_bodies, live_bodies, sel_g, sel_bid
                    )
                    local_t = 0
                    pending_actions.clear()
                    if ensembler is not None:
                        ensembler.reset()

                if not pending_actions:
                    s8 = extract_libero_state_8d(obs)
                    if guide_mode == "clock":
                        cur = min(local_t, len(active_traj) - 1)
                        if g_horizon == 6:
                            pg = sample_multistep_guidance(active_traj, cur, offsets=(0, 1, 2, 4, 8, 16)).copy()
                        elif g_horizon == 4:
                            pg = sample_multistep_guidance(active_traj, cur, offsets=(2, 4, 8, 16)).copy()
                        else:
                            pg = sample_guidance_poses(active_traj, cur, stride=8, num_guidance=g_horizon).copy()
                        if closed_loop_replan and replan_count == 0 and len(grasp_phases) == 1:
                            g_i, bid = grasp_phases[0]
                            if bid is not None and local_t <= g_i + 6:
                                dp_live = np.clip(env.sim.data.body_xpos[bid] - init_bodies[bid], -0.06, 0.06).astype(np.float32)
                                pg[:, :3] += dp_live[None, :]
                    else:
                        pg = guide.step(s8)
                    s_t = torch.from_numpy(s8[None]).to(dev)
                    g_t = torch.from_numpy(pg[None]).to(dev)
                    if mask_pointcloud:
                        pc_t = None
                    else:
                        pcd = extract_libero_pointcloud_ondemand(
                            env.sim, s8[:3], num_points=512, depth_noise_max=noise_m, seed=ep_seed * 1000 + step_i
                        )
                        pc_t = torch.from_numpy(pcd[None]).to(dev)
                    if num_samples > 1 and hasattr(policy, "denoise_step"):
                        chunk = policy.predict_action(s_t, g_t, pc_t, mask_pointcloud=mask_pointcloud, num_samples=num_samples)[0].cpu().numpy()
                    else:
                        chunk = policy.predict_action(s_t, g_t, pc_t, mask_pointcloud=mask_pointcloud)[0].cpu().numpy()
                    if ensembler is not None:
                        act = ensembler.update(chunk, step=local_t)
                        act[-1] = chunk[0, -1]
                        pending_actions = [act]
                    else:
                        pending_actions = [chunk[j] for j in range(min(exec_steps, len(chunk)))]

                raw_act = pending_actions.pop(0)
                if is_se3:
                    # Closed-loop 8D SE(3) virtual-target -> 7D LIBERO OSC_POSE feedback at every step!
                    cur_s8 = extract_libero_state_8d(obs)
                    act = virtual_se3_to_libero_osc(raw_act, cur_s8)
                else:
                    act = np.clip(raw_act, -1.0, 1.0)
                    act[6] = 1.0 if act[6] >= 0.0 else -1.0
                obs, reward, done, info = env.step(act.tolist())
                ep_steps += 1
                local_t += 1
                if done or reward > 0.5:
                    successes += 1
                    break

            steps_list.append(ep_steps)

    env.close()
    n_eval = max(len(test_keys), 1)
    return {
        "suite": suite_name,
        "task_id": task_id,
        "task_name": task.name,
        "language": task.language,
        "n_episodes": n_eval,
        "successes": successes,
        "sr": round(successes / n_eval, 4),
        "mean_steps": round(float(np.mean(steps_list)), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Frozen GAE on All 4 LIBERO Suites.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--suites", nargs="+", default=list(LIBERO_SUITES))
    parser.add_argument("--dataset-root", type=Path, default=Path("/home/tiger/libero_datasets"))
    parser.add_argument("--num-episodes", type=int, default=10, help="Held-out demos per task (max 10 from demos 40..49)")
    parser.add_argument("--noise-cm", type=float, default=0.0, help="VLM 3D/depth noise amplitude in cm")
    parser.add_argument("--exec-steps", type=int, default=4, help="Actions executed per diffusion chunk (1=TE, 4=fast)")
    parser.add_argument("--no-temporal-ensemble", action="store_true")
    parser.add_argument("--ensemble-decay", type=float, default=0.5)
    parser.add_argument("--mask-pointcloud", action="store_true", help="Evaluate Stage-1 style with masked pointcloud")
    parser.add_argument("--num-waypoints", type=int, default=0, help="0 = adaptive horizon-scaled kinetic keyframes")
    parser.add_argument("--guide-mode", type=str, default="clock", choices=["clock", "progress"])
    parser.add_argument("--interpolation", type=str, default="pchip", choices=["pchip", "bspline", "linear"])
    parser.add_argument("--guidance-source", type=str, default="se3_targets", choices=["se3_targets", "states"])
    parser.add_argument("--precision", type=str, default="fp32", choices=["fp32", "bf16", "int8"])
    parser.add_argument("--curvature-rdp", action="store_true", help="Use Ramer-Douglas-Peucker curvature kinetic keyframes")
    parser.add_argument("--closed-loop-replan", action="store_true", help="Enable Section 3.2 free-body visual tracking & recovery replanning")
    parser.add_argument("--num-samples", type=int, default=1, help="Parallel zero-lag DDIM samples averaged per step")
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--workers-per-gpu", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-json", type=Path, default=Path("outputs/libero_gae/libero_eval.json"))
    args = parser.parse_args()

    t0 = time.time()
    from libero.libero import benchmark

    bdict = benchmark.get_benchmark_dict()
    jobs = []
    job_idx = 0
    for s_name in args.suites:
        suite = bdict[s_name]()
        for tid in range(suite.n_tasks):
            gpu_id = args.gpus[job_idx % len(args.gpus)]
            jobs.append(
                (
                    s_name,
                    tid,
                    str(args.ckpt),
                    str(args.dataset_root),
                    args.num_episodes,
                    args.noise_cm / 100.0,
                    args.exec_steps,
                    not args.no_temporal_ensemble,
                    args.ensemble_decay,
                    args.mask_pointcloud,
                    args.num_waypoints,
                    args.guide_mode,
                    args.interpolation,
                    args.guidance_source,
                    args.precision,
                    args.curvature_rdp,
                    args.closed_loop_replan,
                    args.num_samples,
                    f"cuda:{gpu_id}",
                    args.seed,
                )
            )
            job_idx += 1

    max_workers = max(1, len(args.gpus) * args.workers_per_gpu)
    print(
        f"Evaluating {args.ckpt} across {len(jobs)} LIBERO tasks ({args.num_episodes} held-out eps/task, "
        f"noise={args.noise_cm}cm, exec={args.exec_steps}, mask_pcd={args.mask_pointcloud}) "
        f"on GPUs {args.gpus} ({max_workers} workers)...",
        flush=True,
    )

    per_task = []
    with cf.ProcessPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(_eval_task_worker, jobs):
            per_task.append(res)
            print(
                f"  [{len(per_task):02d}/{len(jobs):02d}] {res['suite']:14s} t{res['task_id']:02d} | "
                f"SR={res['sr']*100:5.1f}% ({res['successes']}/{res['n_episodes']}) | "
                f"steps={res['mean_steps']:5.1f} | {res['language'][:55]}",
                flush=True,
            )

    suite_summary = {}
    for s_name in args.suites:
        rows = [r for r in per_task if r["suite"] == s_name]
        sr = float(np.mean([r["sr"] for r in rows])) if rows else 0.0
        suite_summary[s_name] = round(sr, 4)
    overall_sr = round(float(np.mean([r["sr"] for r in per_task])), 4) if per_task else 0.0

    report = {
        "ckpt": str(args.ckpt),
        "noise_cm": args.noise_cm,
        "exec_steps": args.exec_steps,
        "mask_pointcloud": args.mask_pointcloud,
        "num_episodes_per_task": args.num_episodes,
        "overall_sr": overall_sr,
        "suite_summary": suite_summary,
        "elapsed_sec": round(time.time() - t0, 1),
        "per_task": per_task,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ LIBERO SUMMARY ================", flush=True)
    for s_name, sr in suite_summary.items():
        print(f"  {s_name:16s}: {sr*100:5.1f}%", flush=True)
    print(f"  {'OVERALL (40 tasks)':16s}: {overall_sr*100:5.1f}%  ({report['elapsed_sec']}s)", flush=True)
    print(f"Saved -> {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
