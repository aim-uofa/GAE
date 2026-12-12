#!/usr/bin/env python3
"""Train the Generalizable Action Expert (GAE) via Two-Stage APPF vs w/o APPF Baseline.

Reproduces Section 3.3 & Section 6 APPF ablation:
  1. APPF Stage 1 (Action Pre-training): Masks point cloud features f_t^{pc}=0 and trains
     on large-batch trajectory tracking data.
  2. APPF Stage 2 (Pointcloud Fine-tuning): Unmasks f_t^{pc} and fine-tunes with uncolored
     512-point foreground point clouds O_pcd and guidance noise scale = 0.10 (Table 3).
  3. Optional Baseline (`--also-train-wo-appf`): Trains `w/o APPF` jointly from scratch
     under identical Stage 2 pointcloud budget for direct comparison.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from gae.policy.diffusion_policy import GAEDiffusionPolicy, GAEPolicyConfig
from gae.sim.tabletop_env import build_appf_datasets
from gae.training.appf_trainer import (
    APPFTrainConfig,
    APPFTrainer,
    GAETrajectoryDataset,
    save_gae_checkpoint,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GAE via APPF Two-Stage Paradigm.")
    parser.add_argument("--stage1-episodes", type=int, default=260)
    parser.add_argument("--stage2-episodes", type=int, default=80)
    parser.add_argument("--stage1-epochs", type=int, default=45)
    parser.add_argument("--stage2-epochs", type=int, default=45)
    parser.add_argument("--stage1-batch-size", type=int, default=256)
    parser.add_argument("--stage2-batch-size", type=int, default=64)
    parser.add_argument("--guidance-noise", type=float, default=0.10, help="Table 3 optimal: 0.10")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--also-train-wo-appf", action="store_true", help="Also train w/o APPF joint baseline.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gae_appf"))
    args = parser.parse_args()

    t0 = time.time()
    print(f"Building APPF datasets (Stage 1: {args.stage1_episodes} eps, Stage 2: {args.stage2_episodes} eps)...")
    s1_raw, s2_raw = build_appf_datasets(
        num_stage1_episodes=args.stage1_episodes,
        num_stage2_episodes=args.stage2_episodes,
        num_steps=40,
        action_chunk=8,
        num_points=512,
        seed=args.seed,
    )
    ds_stage1 = GAETrajectoryDataset(
        states=s1_raw["states"],
        guidance_poses=s1_raw["guidance_poses"],
        action_chunks=s1_raw["action_chunks"],
        pointclouds=None,
    )
    ds_stage2 = GAETrajectoryDataset(
        states=s2_raw["states"],
        guidance_poses=s2_raw["guidance_poses"],
        action_chunks=s2_raw["action_chunks"],
        pointclouds=s2_raw["pointclouds"],
    )
    print(f"Stage 1 chunks: {len(ds_stage1)} | Stage 2 pointcloud chunks: {len(ds_stage2)}")

    policy_cfg = GAEPolicyConfig(
        action_dim=8,
        state_dim=8,
        guidance_dim=8,
        action_chunk=8,
        num_points=512,
        num_train_timesteps=500,
        num_inference_steps=10,
        guidance_noise_scale=args.guidance_noise,
    )
    train_cfg = APPFTrainConfig(
        lr=args.lr,
        weight_decay=1e-6,
        stage1_epochs=args.stage1_epochs,
        stage1_batch_size=args.stage1_batch_size,
        stage2_epochs=args.stage2_epochs,
        stage2_batch_size=args.stage2_batch_size,
        stage2_guidance_noise=args.guidance_noise,
        device=args.device,
        seed=args.seed,
    )

    # --- Train APPF Two-Stage GAE ---
    policy = GAEDiffusionPolicy(policy_cfg)
    trainer = APPFTrainer(policy, train_cfg)
    print(f"Training GAE on device: {trainer.device} | Params: {sum(p.numel() for p in policy.parameters()):,}")

    hist_s1 = trainer.train_stage1_action_pretrain(ds_stage1, fit_norm=True)
    save_gae_checkpoint(
        args.output_dir / "gae_stage1_pretrained.pt",
        trainer.ema_policy,
        extra_meta={"stage": "stage1_action_pretrain", "final_loss": hist_s1[-1]},
    )

    hist_s2 = trainer.train_stage2_pointcloud_finetune(ds_stage2, lr_scale=0.5)
    appf_ckpt = save_gae_checkpoint(
        args.output_dir / "gae_appf_frozen.pt",
        trainer.ema_policy,
        extra_meta={
            "stage": "stage2_appf_complete",
            "stage1_final_loss": hist_s1[-1],
            "stage2_final_loss": hist_s2[-1],
        },
    )
    print(f"Saved frozen APPF GAE checkpoint -> {appf_ckpt}")

    summary = {
        "device": str(trainer.device),
        "params": sum(p.numel() for p in policy.parameters()),
        "stage1_chunks": len(ds_stage1),
        "stage2_chunks": len(ds_stage2),
        "stage1_loss_start": hist_s1[0],
        "stage1_loss_end": hist_s1[-1],
        "stage2_loss_start": hist_s2[0],
        "stage2_loss_end": hist_s2[-1],
    }

    # --- Optional: Train `w/o APPF` Joint Baseline ---
    if args.also_train_wo_appf:
        print("\nTraining `w/o APPF` joint baseline from scratch...")
        base_policy = GAEDiffusionPolicy(policy_cfg)
        base_trainer = APPFTrainer(base_policy, train_cfg)
        hist_wo = base_trainer.train_joint_from_scratch(ds_stage2, epochs=args.stage2_epochs)
        wo_ckpt = save_gae_checkpoint(
            args.output_dir / "gae_wo_appf.pt",
            base_trainer.ema_policy,
            extra_meta={"stage": "wo_appf_joint", "final_loss": hist_wo[-1]},
        )
        print(f"Saved w/o APPF checkpoint -> {wo_ckpt}")
        summary["wo_appf_loss_start"] = hist_wo[0]
        summary["wo_appf_loss_end"] = hist_wo[-1]

    summary["elapsed_sec"] = round(time.time() - t0, 2)
    (args.output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone in {summary['elapsed_sec']}s. Summary:\n{json.dumps(summary, indent=2)}")


if __name__ == "__main__":
    main()
