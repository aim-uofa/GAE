#!/usr/bin/env python3
"""Quantitative Action Jerk Suppression Benchmark (Acceptance Criterion: >=75% Suppression).

Compares executed robot trajectories with smoothing DISABLED (Linear interpolation + open-loop
unsmoothed chunk execution `exec_steps=4`, no temporal ensembling) vs smoothing ENABLED
(Cubic B-Spline guidance + Receding-Horizon Temporal Action Ensembling `exec_steps=1`)
on real Frozen GAE policies across 40 Tabletop Clutter episodes and saves a publication-grade
visual comparison figure + JSON report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gae.eval.smoothness import compute_jerk_suppression_report
from gae.interface.spline import sample_guidance_poses
from gae.policy.temporal_ensemble import TemporalActionEnsembler
from gae.sim.tabletop_env import TabletopGAEEnv
from gae.training.appf_trainer import load_gae_checkpoint
from gae.vlm.planner import OracleVLMPlanner


@torch.no_grad()
def run_tabletop_jerk_benchmark(
    ckpt_path: Path,
    num_episodes: int = 40,
    noise_cm: float = 1.0,
    device: str = "auto",
    seed: int = 2026,
    output_dir: Path = Path("outputs/acceptance_demo"),
) -> dict:
    policy, _ = load_gae_checkpoint(ckpt_path, device=device)
    dev = next(policy.parameters()).device
    env = TabletopGAEEnv(seed=seed)
    episodes = [env.sample_episode(num_steps=40, cluttered=True) for _ in range(num_episodes)]
    cam = env.cameras["front"]
    noise_m = noise_cm / 100.0
    num_steps = 40

    lin_trajs, bs_trajs, pcds = [], [], []
    for i, ep in enumerate(episodes):
        vlm = OracleVLMPlanner(pixel_noise_std=4.0, depth_noise_max=noise_m, seed=seed + i)
        plan = vlm.plan_from_keypoints(
            gt_waypoints_base=ep.vlm_waypoints,
            target_quat=ep.target_quat,
            gripper_states=ep.vlm_grippers,
            intrinsics=cam.intrinsics,
            img_w=cam.width,
            img_h=cam.height,
            cam_to_base=cam.cam_to_base,
        )
        lin_trajs.append(
            plan.to_base_trajectory(
                cam.intrinsics, cam.width, cam.height, cam.cam_to_base, num_steps=num_steps, interpolation="linear"
            )["poses"]
        )
        bs_trajs.append(
            plan.to_base_trajectory(
                cam.intrinsics, cam.width, cam.height, cam.cam_to_base, num_steps=num_steps, interpolation="bspline"
            )["poses"]
        )
        pcds.append(env.sample_scene_pointcloud(ep, num_points=512, depth_noise_max=noise_m, seed=seed + 5000 + i))

    pc_t = torch.from_numpy(np.stack(pcds, axis=0)).to(dev)
    B = len(episodes)

    # 1. UNSMOOTHED BASELINE (Smoothing OFF): Linear waypoint interpolation + open-loop 8-step chunk (NO B-Spline, NO TE)
    states_raw = np.stack([ep.expert_poses[0].copy() for ep in episodes], axis=0)
    raw_hist = [[states_raw[i].copy()] for i in range(B)]
    torch.manual_seed(seed)
    step = 0
    while step < num_steps - 1:
        pg_b = np.stack([sample_guidance_poses(lin_trajs[i], current_step=step, stride=8) for i in range(B)], axis=0)
        chunks = policy.predict_action(
            torch.from_numpy(states_raw).to(dev),
            torch.from_numpy(pg_b).to(dev),
            pc_t,
        ).cpu().numpy()
        n_exec = min(8, num_steps - 1 - step)
        for k in range(n_exec):
            states_raw = chunks[:, k, :].copy()
            for i in range(B):
                raw_hist[i].append(states_raw[i].copy())
        step += n_exec

    # 2. SMOOTHED GAE (Smoothing ON): Cubic B-Spline + Zero-Lag Chunk Savitzky-Golay + Receding-Horizon TE
    states_sm = np.stack([ep.expert_poses[0].copy() for ep in episodes], axis=0)
    sm_hist = [[states_sm[i].copy()] for i in range(B)]
    ensembler = TemporalActionEnsembler(
        action_chunk=8, action_dim=8, decay=0.05, batch_size=B, chunk_savgol_smooth=True
    )
    torch.manual_seed(seed)
    for step in range(num_steps - 1):
        pg_b = np.stack([sample_guidance_poses(bs_trajs[i], current_step=step, stride=8) for i in range(B)], axis=0)
        chunks = policy.predict_action(
            torch.from_numpy(states_sm).to(dev),
            torch.from_numpy(pg_b).to(dev),
            pc_t,
        ).cpu().numpy()
        states_sm = ensembler.update(chunks, step=step)
        for i in range(B):
            sm_hist[i].append(states_sm[i].copy())

    raw_trajs = [np.asarray(h, dtype=np.float32) for h in raw_hist]
    smooth_trajs = [np.asarray(h, dtype=np.float32) for h in sm_hist]

    raw_ok = sum(
        1 for i, ep in enumerate(episodes) if env.evaluate_rollout(raw_trajs[i], ep)["success"]
    )
    sm_ok = sum(
        1 for i, ep in enumerate(episodes) if env.evaluate_rollout(smooth_trajs[i], ep)["success"]
    )

    report = compute_jerk_suppression_report(raw_trajs, smooth_trajs, dt=0.05, threshold_pct=75.0)
    guid_report = compute_jerk_suppression_report(lin_trajs, bs_trajs, dt=0.05, threshold_pct=75.0)
    report["guidance_layer_jerk_suppression_pct"] = guid_report["jerk_rms_suppression_pct"]
    report["raw_baseline_sr"] = round(raw_ok / B, 4)
    report["smoothed_gae_sr"] = round(sm_ok / B, 4)
    report["ckpt"] = str(ckpt_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        r0, s0 = raw_trajs[0][:, :3], smooth_trajs[0][:, :3]
        dt = 0.05
        j_r = np.linalg.norm(np.diff(r0, n=3, axis=0) / (dt**3), axis=-1)
        j_s = np.linalg.norm(np.diff(s0, n=3, axis=0) / (dt**3), axis=-1)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)
        axes[0].plot(j_r, color="#dc2626", lw=1.8, alpha=0.85, label=f"Unsmoothed (Linear + Raw): RMS={report['raw_jerk_rms']:.2f} m/s³")
        axes[0].plot(j_s, color="#16a34a", lw=2.0, label=f"Smoothed GAE (B-Spline + TE): RMS={report['smooth_jerk_rms']:.2f} m/s³")
        axes[0].set_title(f"3rd-Order Translational Jerk Profile\nSuppression Rate = {report['jerk_rms_suppression_pct']:.1f}% (Target ≥75%)")
        axes[0].set_xlabel("Control Step (20 Hz)")
        axes[0].set_ylabel("Jerk Magnitude ||d³p/dt³|| (m/s³)")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(fontsize=8)

        metrics_names = ["Jerk RMS\nSuppression", "Peak Jerk\nSuppression", "Accel RMS\nSuppression", "Action TV\nSuppression"]
        vals = [
            report["jerk_rms_suppression_pct"],
            report["jerk_peak_suppression_pct"],
            report["accel_rms_suppression_pct"],
            report["action_tv_suppression_pct"],
        ]
        bars = axes[1].bar(metrics_names, vals, color=["#2563eb", "#0891b2", "#16a34a", "#7c3aed"], alpha=0.9)
        axes[1].axhline(75.0, color="#dc2626", ls="--", lw=1.5, label="Acceptance Threshold (75%)")
        for b, v in zip(bars, vals):
            axes[1].text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
        axes[1].set_ylim(0, 108)
        axes[1].set_ylabel("Suppression Rate (%)")
        axes[1].set_title("GAE Kinematic Jitter Suppression Summary")
        axes[1].grid(True, axis="y", alpha=0.3)
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig_path = output_dir / "jerk_suppression_comparison.png"
        fig.savefig(fig_path)
        plt.close(fig)
        report["figure_path"] = str(fig_path)
    except Exception:
        pass

    (output_dir / "jerk_suppression_tabletop.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=Path("outputs/tabletop_v2_sample/gae_appf_frozen.pt"))
    parser.add_argument("--num-episodes", type=int, default=40)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/acceptance_demo"))
    args = parser.parse_args()
    res = run_tabletop_jerk_benchmark(args.ckpt, num_episodes=args.num_episodes, output_dir=args.output_dir)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
