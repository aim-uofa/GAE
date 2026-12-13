#!/usr/bin/env python3
"""Train a Single Universal Frozen GAE Action Expert across ALL 4 LIBERO Suites via APPF.

Trains one task-agnostic, language-free GAE diffusion policy (`S_t, P_g, O_pcd -> 7D OSC_POSE chunk`)
across all 40 LIBERO tasks (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`):
  - APPF Stage 1: Large-batch Action Pre-training on ~240,000 trajectory chunks (pointcloud masked)
  - APPF Stage 2: Pointcloud Fine-tuning with Geometry-Aware PointNetV2 + APPF tanh gate on real
    512-point uncolored LIBERO RGB-D point clouds + multi-scale guidance noise perturbation
  - Optional `--also-train-wo-appf`: Joint baseline from scratch under identical Stage 2 pointcloud budget
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from gae.policy.diffusion_policy import GAEDiffusionPolicy, GAEPolicyConfig
from gae.training.appf_trainer import (
    APPFTrainConfig,
    APPFTrainer,
    GAETrajectoryDataset,
    save_gae_checkpoint,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Universal LIBERO GAE via APPF on H20.")
    parser.add_argument("--data-dir", type=Path, default=Path("/home/tiger/GAE/data/libero_gae"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/libero_gae"))
    parser.add_argument("--stage1-epochs", type=int, default=60)
    parser.add_argument("--stage2-epochs", type=int, default=80)
    parser.add_argument("--stage1-batch-size", type=int, default=1024)
    parser.add_argument("--stage2-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--stage2-lr-scale", type=float, default=0.5)
    parser.add_argument("--pcd-lr-mult", type=float, default=3.0)
    parser.add_argument("--guidance-noise", type=float, default=0.10)
    parser.add_argument("--guidance-noise-max", type=float, default=0.80)
    parser.add_argument("--state-jitter", type=float, default=0.012, help="3D EE state jitter (m) for closed-loop drift recovery (8D SE3)")
    parser.add_argument("--pcd-gate-init", type=float, default=0.15)
    parser.add_argument("--unet-dims", nargs="+", type=int, default=[256, 512, 1024])
    parser.add_argument("--pcd-embed-dim", type=int, default=256)
    parser.add_argument("--prediction-type", type=str, default="sample", choices=["sample", "v_prediction", "epsilon"])
    parser.add_argument("--also-train-wo-appf", action="store_true")
    parser.add_argument("--stage1-only", action="store_true")
    parser.add_argument("--resume-stage1-ckpt", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    print(f"Loading LIBERO Stage 1 dataset from {args.data_dir / 'stage1_actions.npz'}...", flush=True)
    s1 = np.load(args.data_dir / "stage1_actions.npz")
    g_arr = s1["guidance_poses"]
    g_horizon = 1 if g_arr.ndim == 2 else int(g_arr.shape[1])
    act_dim = int(s1["action_chunks"].shape[-1])
    is_se3 = act_dim == 8
    ds1 = GAETrajectoryDataset(s1["states"], g_arr, s1["action_chunks"], pointclouds=None)
    print(f"Stage 1 chunks: {len(ds1):,} | act_dim={act_dim} (se3={is_se3}) | guidance_horizon={g_horizon}", flush=True)

    policy_cfg = GAEPolicyConfig(
        action_dim=act_dim,
        state_dim=8,
        guidance_dim=8,
        guidance_horizon=g_horizon,
        action_chunk=8,
        num_points=512,
        pcd_embed_dim=args.pcd_embed_dim,
        state_embed_dim=128,
        guidance_embed_dim=128,
        diffusion_step_embed_dim=128,
        unet_down_dims=tuple(args.unet_dims),
        num_train_timesteps=500,
        num_inference_steps=10,
        prediction_type=args.prediction_type,
        pcd_encoder_type="pointnet_v2",
        use_pcd_gate=True,
        pcd_gate_init=args.pcd_gate_init,
        guidance_noise_scale=args.guidance_noise,
        guidance_noise_max_scale=args.guidance_noise_max,
        state_jitter_std=args.state_jitter if is_se3 else 0.0,
        relative_action=is_se3,   # True for 8D SE(3) target poses (paper default); False for 7D OSC deltas
        relative_guidance=True,   # Guidance P_g still expressed relative to S_t for spatial invariance
        relative_pcd_z=True,      # Table-height invariant across libero_object (z~0) & spatial/goal/10 (z~0.85)
    )
    train_cfg = APPFTrainConfig(
        lr=args.lr,
        weight_decay=1e-6,
        stage1_epochs=args.stage1_epochs,
        stage1_batch_size=args.stage1_batch_size,
        stage2_epochs=args.stage2_epochs,
        stage2_batch_size=args.stage2_batch_size,
        stage1_guidance_noise=0.03,
        stage2_guidance_noise=args.guidance_noise,
        stage2_pcd_lr_mult=args.pcd_lr_mult,
        lr_warmup_epochs=3,
        num_workers=4,
        device=args.device,
        seed=args.seed,
    )

    policy = GAEDiffusionPolicy(policy_cfg)
    trainer = APPFTrainer(policy, train_cfg)
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"LIBERO Universal GAE on {trainer.device} | Params: {n_params:,} | UNet={policy_cfg.unet_down_dims}", flush=True)

    if args.resume_stage1_ckpt is not None and args.resume_stage1_ckpt.exists():
        from gae.training.appf_trainer import load_gae_checkpoint

        loaded, _ = load_gae_checkpoint(args.resume_stage1_ckpt, device=args.device)
        trainer.policy.load_state_dict(loaded.state_dict())
        trainer.ema_policy.load_state_dict(loaded.state_dict())
        hist_s1 = [0.0]
        print(f"Resumed Stage 1 weights from {args.resume_stage1_ckpt}", flush=True)
    else:
        hist_s1 = trainer.train_stage1_action_pretrain(ds1, fit_norm=True)
        s1_ckpt = save_gae_checkpoint(
            args.output_dir / "libero_gae_stage1.pt",
            trainer.ema_policy,
            extra_meta={"stage": "stage1_libero", "chunks": len(ds1), "loss": hist_s1[-1]},
        )
        print(f"Saved LIBERO Stage 1 checkpoint -> {s1_ckpt}", flush=True)

    summary: dict = {
        "params": n_params,
        "guidance_horizon": g_horizon,
        "stage1_chunks": len(ds1),
        "stage1_loss_end": hist_s1[-1],
    }

    if not args.stage1_only:
        s2_path = args.data_dir / "stage2_pcd.npz"
        print(f"\nLoading LIBERO Stage 2 RGB-D pointcloud dataset from {s2_path}...", flush=True)
        s2 = np.load(s2_path)
        ds2 = GAETrajectoryDataset(s2["states"], s2["guidance_poses"], s2["action_chunks"], s2["pointclouds"])
        print(f"Stage 2 RGB-D pointcloud chunks: {len(ds2):,}", flush=True)

        hist_s2 = trainer.train_stage2_pointcloud_finetune(ds2, lr_scale=args.stage2_lr_scale)
        s2_ckpt = save_gae_checkpoint(
            args.output_dir / "libero_gae_appf_frozen.pt",
            trainer.ema_policy,
            extra_meta={
                "stage": "stage2_appf_libero",
                "stage1_chunks": len(ds1),
                "stage2_chunks": len(ds2),
                "stage1_loss": hist_s1[-1],
                "stage2_loss": hist_s2[-1],
            },
        )
        print(f"Saved LIBERO Frozen APPF GAE -> {s2_ckpt}", flush=True)
        summary["stage2_chunks"] = len(ds2)
        summary["stage2_loss_start"] = hist_s2[0]
        summary["stage2_loss_end"] = hist_s2[-1]

        if args.also_train_wo_appf:
            print("\nTraining LIBERO `w/o APPF` joint baseline from scratch...", flush=True)
            wo_policy = GAEDiffusionPolicy(policy_cfg)
            wo_trainer = APPFTrainer(wo_policy, train_cfg)
            hist_wo = wo_trainer.train_joint_from_scratch(ds2, epochs=args.stage2_epochs)
            wo_ckpt = save_gae_checkpoint(
                args.output_dir / "libero_gae_wo_appf.pt",
                wo_trainer.ema_policy,
                extra_meta={"stage": "wo_appf_libero", "chunks": len(ds2), "loss": hist_wo[-1]},
            )
            print(f"Saved LIBERO w/o APPF -> {wo_ckpt}", flush=True)
            summary["wo_appf_loss_end"] = hist_wo[-1]

    summary["elapsed_sec"] = round(time.time() - t0, 2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nLIBERO training finished in {summary['elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
