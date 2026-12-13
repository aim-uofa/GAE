#!/usr/bin/env python3
"""Multi-GPU DDP APPF Trainer for Standalone >=1B Continuous Action Diffusion Transformer (GAE-DiT-1B).

Trains `GAEDiTActionExpert` (1.031B params, 24-layer D=1536 adaLN-Zero DiT) via two-stage APPF:
  - APPF Stage 1: Action Pre-training on 271K LIBERO 8D SE(3) chunks across 4xNVIDIA H20 (BF16 DDP)
  - APPF Stage 2: Pointcloud Fine-tuning on 23K RGB-D 512-pt pointcloud chunks with tanh residual gate

Launch on 4xH20:
  torchrun --nproc_per_node=4 scripts/train_libero_dit1b.py --output-dir outputs/libero_dit1b
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from gae.policy.diffusion_policy import _align_quaternions_to_ref
from gae.policy.dit_action_expert import GAEDiTActionExpert, GAEDiTConfig
from gae.training.appf_trainer import GAETrajectoryDataset, save_gae_checkpoint


def _setup_ddp() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world_size, local_rank, torch.device(f"cuda:{local_rank}")
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, dev


def _fit_normalizer(policy: GAEDiTActionExpert, ds: GAETrajectoryDataset) -> None:
    states = ds.states
    actions = ds.action_chunks
    aligned = _align_quaternions_to_ref(actions, states, policy.cfg.action_dim)
    raw_act = aligned - states.unsqueeze(1)
    if policy.cfg.action_dim == 8:
        raw_act[..., 7] = actions[..., 7]
    elif policy.cfg.action_dim == 16:
        raw_act[..., 7] = actions[..., 7]
        raw_act[..., 15] = actions[..., 15]
    flat_act = raw_act.reshape(-1, raw_act.shape[-1])
    act_mean = flat_act.mean(dim=0)
    act_std = torch.clamp(flat_act.std(dim=0), min=0.02)
    state_mean = states.mean(dim=0)
    state_std = torch.clamp(states.std(dim=0), min=0.05)
    policy.set_normalizer(act_mean, act_std, state_mean, state_std)


def _train_stage(
    model_ddp: torch.nn.Module,
    raw_model: GAEDiTActionExpert,
    ema_model: GAEDiTActionExpert,
    dataset: GAETrajectoryDataset,
    epochs: int,
    batch_size_per_gpu: int,
    lr: float,
    pcd_lr_mult: float,
    mask_pointcloud: bool,
    guidance_noise: float,
    rank: int,
    world_size: int,
    device: torch.device,
    stage_name: str,
) -> list[float]:
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    loader = DataLoader(
        dataset,
        batch_size=batch_size_per_gpu,
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=(world_size > 1),
        num_workers=4,
        pin_memory=True,
    )

    if pcd_lr_mult != 1.0:
        pcd_p, other_p = [], []
        for name, param in raw_model.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("pcd_encoder") or name == "pcd_gate":
                pcd_p.append(param)
            else:
                other_p.append(param)
        groups = [{"params": other_p, "lr": lr}]
        if pcd_p:
            groups.append({"params": pcd_p, "lr": lr * pcd_lr_mult})
        optimizer = torch.optim.AdamW(groups, weight_decay=1e-5, fused=(device.type == "cuda"))
    else:
        optimizer = torch.optim.AdamW(raw_model.parameters(), lr=lr, weight_decay=1e-5, fused=(device.type == "cuda"))

    warmup = min(2, max(epochs // 5, 1))

    def _lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup:
            return float(ep_idx + 1) / float(warmup)
        prog = float(ep_idx - warmup) / float(max(epochs - warmup, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    ema_step = 0
    history: list[float] = []

    for epoch in range(1, epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model_ddp.train()
        ep_loss = 0.0
        n_b = 0
        t_ep = time.time()
        for batch in loader:
            state = batch["state"].to(device, non_blocking=True)
            guidance = batch["guidance_pose"].to(device, non_blocking=True)
            actions = batch["actions"].to(device, non_blocking=True)
            pcd = batch["pointcloud"].to(device, non_blocking=True) if ("pointcloud" in batch and not mask_pointcloud) else None

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model_ddp(
                    state=state,
                    guidance_pose=guidance,
                    actions=actions,
                    pointcloud=pcd,
                    mask_pointcloud=mask_pointcloud,
                    guidance_noise_scale=guidance_noise,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            optimizer.step()

            # EMA update on rank 0 (or all ranks identically since DDP syncs grads!)
            ema_step += 1
            d = min(0.995, (1.0 + ema_step) / (10.0 + ema_step))
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), raw_model.parameters()):
                    p_ema.mul_(d).add_(p, alpha=1.0 - d)

            ep_loss += float(loss.item())
            n_b += 1

        scheduler.step()
        avg_loss = ep_loss / max(n_b, 1)
        history.append(avg_loss)
        if rank == 0:
            gate_str = ""
            if (not mask_pointcloud) and raw_model.pcd_gate is not None:
                gate_str = f" | |gate|={float(torch.tanh(raw_model.pcd_gate).abs().mean().item()):.3f}"
            print(
                f"[{stage_name}] Ep {epoch:02d}/{epochs:02d} | Loss: {avg_loss:.5f}{gate_str} | {time.time()-t_ep:.1f}s",
                flush=True,
            )
    return history


class _DDPLossWrapper(torch.nn.Module):
    def __init__(self, policy: GAEDiTActionExpert):
        super().__init__()
        self.policy = policy

    def forward(self, state, guidance_pose, actions, pointcloud=None, mask_pointcloud=False, guidance_noise_scale=None):
        return self.policy.compute_loss(
            state=state,
            guidance_pose=guidance_pose,
            actions=actions,
            pointcloud=pointcloud,
            mask_pointcloud=mask_pointcloud,
            guidance_noise_scale=guidance_noise_scale,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GAE-DiT-1B (>=1B Continuous Action Transformer) via APPF on 4xH20.")
    parser.add_argument("--data-dir", type=Path, default=Path("/home/tiger/GAE/data/libero_gae_v5_se3"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/libero_dit1b"))
    parser.add_argument("--preset", type=str, default="1b", choices=["1b", "300m", "base"])
    parser.add_argument("--stage1-epochs", type=int, default=20)
    parser.add_argument("--stage2-epochs", type=int, default=20)
    parser.add_argument("--stage1-bs-per-gpu", type=int, default=256)
    parser.add_argument("--stage2-bs-per-gpu", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--stage2-lr-scale", type=float, default=0.05)
    parser.add_argument("--pcd-lr-mult", type=float, default=20.0)
    parser.add_argument("--stage1-noise", type=float, default=0.015)
    parser.add_argument("--stage2-noise", type=float, default=0.06)
    parser.add_argument("--stage2-noise-max", type=float, default=0.35)
    parser.add_argument("--state-jitter", type=float, default=0.008)
    parser.add_argument("--resume-ckpt", type=Path, default=None, help="Optional pretrained DiT Stage-1 weights to polish")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rank, world_size, local_rank, device = _setup_ddp()
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    t0 = time.time()

    s1 = np.load(args.data_dir / "stage1_actions.npz")
    g_arr = s1["guidance_poses"]
    g_horizon = 1 if g_arr.ndim == 2 else int(g_arr.shape[1])
    act_dim = int(s1["action_chunks"].shape[-1])
    ds1 = GAETrajectoryDataset(s1["states"], g_arr, s1["action_chunks"], pointclouds=None)

    cfg = GAEDiTConfig.from_preset(
        args.preset,
        action_dim=act_dim,
        state_dim=act_dim,
        guidance_dim=act_dim,
        guidance_horizon=g_horizon,
        action_chunk=8,
        num_points=512,
        prediction_type="sample",
        pcd_encoder_type="pointnet_v2",
        use_pcd_gate=True,
        pcd_gate_init=0.01,
        guidance_noise_scale=args.stage2_noise,
        guidance_noise_max_scale=args.stage2_noise_max,
        state_jitter_std=args.state_jitter,
        relative_action=True,
        relative_guidance=True,
        relative_pcd_z=True,
    )
    policy = GAEDiTActionExpert(cfg).to(device)
    if args.resume_ckpt is not None and args.resume_ckpt.exists():
        payload = torch.load(args.resume_ckpt, map_location=device, weights_only=False)
        policy.load_state_dict(payload["state_dict"], strict=True)
        if rank == 0:
            print(f"Resumed GAE-DiT weights from {args.resume_ckpt}", flush=True)
    _fit_normalizer(policy, ds1)
    ema_policy = copy.deepcopy(policy).eval()
    for p in ema_policy.parameters():
        p.requires_grad_(False)

    n_params = policy.num_parameters()
    if rank == 0:
        print(
            f"=== GAE-DiT-{args.preset.upper()} | Params: {n_params:,} ({n_params/1e9:.3f}B) | "
            f"World={world_size}xH20 | Stage1={len(ds1):,} chunks | G_horizon={g_horizon} ===",
            flush=True,
        )

    wrapper = _DDPLossWrapper(policy)
    model_ddp = DDP(wrapper, device_ids=[local_rank], find_unused_parameters=True) if world_size > 1 else wrapper

    h1 = _train_stage(
        model_ddp=model_ddp,
        raw_model=policy,
        ema_model=ema_policy,
        dataset=ds1,
        epochs=args.stage1_epochs,
        batch_size_per_gpu=args.stage1_bs_per_gpu,
        lr=args.lr,
        pcd_lr_mult=1.0,
        mask_pointcloud=True,
        guidance_noise=args.stage1_noise,
        rank=rank,
        world_size=world_size,
        device=device,
        stage_name=f"DiT-{args.preset.upper()} APPF Stage 1",
    )

    if rank == 0:
        save_gae_checkpoint(
            args.output_dir / f"libero_dit{args.preset}_stage1.pt",
            ema_policy,
            extra_meta={"stage": "stage1", "params": n_params, "loss": h1[-1], "offsets": [0, 1, 2, 4, 8, 16]},
        )
        print(f"Saved Stage 1 checkpoint -> {args.output_dir / f'libero_dit{args.preset}_stage1.pt'}", flush=True)

    if world_size > 1:
        dist.barrier()

    # Load converged Stage 1 EMA into active model for Stage 2
    policy.load_state_dict(ema_policy.state_dict())
    s2 = np.load(args.data_dir / "stage2_pcd.npz")
    ds2 = GAETrajectoryDataset(s2["states"], s2["guidance_poses"], s2["action_chunks"], s2["pointclouds"])

    h2 = _train_stage(
        model_ddp=model_ddp,
        raw_model=policy,
        ema_model=ema_policy,
        dataset=ds2,
        epochs=args.stage2_epochs,
        batch_size_per_gpu=args.stage2_bs_per_gpu,
        lr=args.lr * args.stage2_lr_scale,
        pcd_lr_mult=args.pcd_lr_mult,
        mask_pointcloud=False,
        guidance_noise=args.stage2_noise,
        rank=rank,
        world_size=world_size,
        device=device,
        stage_name=f"DiT-{args.preset.upper()} APPF Stage 2",
    )

    if rank == 0:
        ckpt_path = save_gae_checkpoint(
            args.output_dir / f"libero_dit{args.preset}_appf_frozen.pt",
            ema_policy,
            extra_meta={
                "stage": "stage2_appf",
                "params": n_params,
                "stage1_loss": h1[-1],
                "stage2_loss": h2[-1],
                "offsets": [0, 1, 2, 4, 8, 16],
            },
        )
        summary = {
            "model": f"GAE-DiT-{args.preset.upper()}",
            "params": n_params,
            "params_billions": round(n_params / 1e9, 4),
            "guidance_horizon": g_horizon,
            "stage1_chunks": len(ds1),
            "stage2_chunks": len(ds2),
            "stage1_loss_end": round(h1[-1], 6),
            "stage2_loss_start": round(h2[0], 6),
            "stage2_loss_end": round(h2[-1], 6),
            "elapsed_sec": round(time.time() - t0, 1),
            "ckpt": str(ckpt_path),
        }
        (args.output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved Frozen GAE-DiT-{args.preset.upper()} -> {ckpt_path} ({summary['elapsed_sec']}s)", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
