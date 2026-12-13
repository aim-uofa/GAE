#!/usr/bin/env python3
"""Train a Single Frozen Multi-Task GAE Action Expert on Real MuJoCo Fetch (Suite B).

Trains one shared 8D SE(3) GAE across FetchReach-v4, FetchPush-v4, and FetchPickAndPlace-v4
via Two-Stage APPF (Stage 1 Action Pre-training -> Stage 2 Pointcloud Fine-tuning), plus
optional `w/o APPF` joint baseline for direct ablation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from gae.policy.diffusion_policy import GAEDiffusionPolicy, GAEPolicyConfig
from gae.sim.mujoco_fetch_env import FETCH_TASKS, collect_fetch_appf_datasets
from gae.training.appf_trainer import (
    APPFTrainConfig,
    APPFTrainer,
    GAETrajectoryDataset,
    save_gae_checkpoint,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Multi-Task GAE on Real MuJoCo Fetch.")
    parser.add_argument("--stage1-eps-per-task", type=int, default=160)
    parser.add_argument("--stage2-eps-per-task", type=int, default=100)
    parser.add_argument("--stage1-epochs", type=int, default=80)
    parser.add_argument("--stage2-epochs", type=int, default=100)
    parser.add_argument("--stage1-batch-size", type=int, default=512)
    parser.add_argument("--stage2-batch-size", type=int, default=128)
    parser.add_argument("--guidance-noise", type=float, default=0.15)
    parser.add_argument("--guidance-noise-max", type=float, default=1.5)
    parser.add_argument("--guidance-horizon", type=int, default=4)
    parser.add_argument("--stage2-lr-scale", type=float, default=0.8)
    parser.add_argument("--state-jitter", type=float, default=0.008)
    parser.add_argument("--pcd-gate-init", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--pcd-lr-mult", type=float, default=3.0)
    parser.add_argument("--also-train-wo-appf", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/fetch_gae"))
    args = parser.parse_args()

    t0 = time.time()
    print(
        f"Collecting real MuJoCo Fetch demos across {FETCH_TASKS} "
        f"(Stage1={args.stage1_eps_per_task}/task, Stage2={args.stage2_eps_per_task}/task)...",
        flush=True,
    )
    s1_raw, s2_raw, expert_sr = collect_fetch_appf_datasets(
        tasks=FETCH_TASKS,
        stage1_eps_per_task=args.stage1_eps_per_task,
        stage2_eps_per_task=args.stage2_eps_per_task,
        guidance_horizon=args.guidance_horizon,
        seed=args.seed,
    )
    print(f"Expert collection SR: {expert_sr}", flush=True)
    ds1 = GAETrajectoryDataset(s1_raw["states"], s1_raw["guidance_poses"], s1_raw["action_chunks"])
    ds2 = GAETrajectoryDataset(
        s2_raw["states"], s2_raw["guidance_poses"], s2_raw["action_chunks"], s2_raw["pointclouds"]
    )
    print(f"Stage 1 chunks: {len(ds1):,} | Stage 2 pointcloud chunks: {len(ds2):,}", flush=True)

    policy_cfg = GAEPolicyConfig(
        action_dim=8,
        state_dim=8,
        guidance_dim=8,
        guidance_horizon=args.guidance_horizon,
        action_chunk=8,
        num_points=512,
        prediction_type="sample",
        pcd_encoder_type="pointnet_v2",
        use_pcd_gate=True,
        pcd_gate_init=args.pcd_gate_init,
        state_jitter_std=args.state_jitter,
        guidance_noise_scale=args.guidance_noise,
        guidance_noise_max_scale=args.guidance_noise_max,
    )
    train_cfg = APPFTrainConfig(
        lr=args.lr,
        stage1_epochs=args.stage1_epochs,
        stage1_batch_size=args.stage1_batch_size,
        stage2_epochs=args.stage2_epochs,
        stage2_batch_size=args.stage2_batch_size,
        stage2_guidance_noise=args.guidance_noise,
        stage2_pcd_lr_mult=args.pcd_lr_mult,
        device=args.device,
        seed=args.seed,
    )

    policy = GAEDiffusionPolicy(policy_cfg)
    trainer = APPFTrainer(policy, train_cfg)
    print(f"Training Multi-Task Fetch GAE on {trainer.device} | Params: {sum(p.numel() for p in policy.parameters()):,}", flush=True)

    h1 = trainer.train_stage1_action_pretrain(ds1, fit_norm=True)
    save_gae_checkpoint(args.output_dir / "fetch_gae_stage1.pt", trainer.ema_policy, {"stage": "stage1", "loss": h1[-1]})

    h2 = trainer.train_stage2_pointcloud_finetune(ds2, lr_scale=args.stage2_lr_scale)
    ckpt = save_gae_checkpoint(
        args.output_dir / "fetch_gae_appf_frozen.pt",
        trainer.ema_policy,
        {"stage": "stage2_appf", "s1_loss": h1[-1], "s2_loss": h2[-1], "expert_sr": expert_sr},
    )
    print(f"Saved Multi-Task Frozen GAE -> {ckpt}", flush=True)

    summary = {
        "tasks": list(FETCH_TASKS),
        "expert_sr": expert_sr,
        "stage1_chunks": len(ds1),
        "stage2_chunks": len(ds2),
        "stage1_loss_end": h1[-1],
        "stage2_loss_end": h2[-1],
    }

    if args.also_train_wo_appf:
        print("\nTraining Multi-Task Fetch `w/o APPF` baseline from scratch...", flush=True)
        wo_policy = GAEDiffusionPolicy(policy_cfg)
        wo_trainer = APPFTrainer(wo_policy, train_cfg)
        h_wo = wo_trainer.train_joint_from_scratch(ds2, epochs=args.stage2_epochs)
        wo_ckpt = save_gae_checkpoint(
            args.output_dir / "fetch_gae_wo_appf.pt",
            wo_trainer.ema_policy,
            {"stage": "wo_appf", "loss": h_wo[-1]},
        )
        print(f"Saved w/o APPF -> {wo_ckpt}", flush=True)
        summary["wo_appf_loss_end"] = h_wo[-1]

    summary["elapsed_sec"] = round(time.time() - t0, 2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone in {summary['elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
