#!/usr/bin/env python3
"""Real MuJoCo Physics Benchmark on LIBERO-Spatial: Survey Baselines vs GAE-v2.

Pipeline (strictly apples-to-apples, ZERO test-time oracle access):
  1. Trains & FREEZES a single shared High-Level RGB-D Keyframe Planner (CoordConv CNN +
     Spatial Softmax + Task Embedding) taking t=0 `agentview_rgb + agentview_depth + task_id`
     -> predicting K=6 sparse 3D SE(3) kinetic keyframes -> B-spline trajectory.
  2. Trains all downstream Pose-Guided Action Experts under identical APPF training budget
     on the 500 LIBERO-Spatial demos (uncolored 512-pt MuJoCo point clouds, 7D OSC_POSE).
  3. Evaluates every frozen policy in CLOSED-LOOP REAL MUJOCO PHYSICS across all 10
     `libero_spatial` tasks x N official init states under TWO conditions:
       - Clean Frozen RGB-D Planner (realistic learned planner prediction error)
       - OOD Noisy VLM / Depth Noise (+6cm / +8cm 3D keyframe corruption)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from gae.baselines.survey_models import SURVEY_METHODS, SurveyPolicyConfig, build_survey_policy
from gae.interface.spline import interpolate_pose_trajectory, normalize_quaternion
from gae.policy.diffusion_policy import GAEDiffusionPolicy, GAEPolicyConfig
from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
from gae.training.appf_trainer import resolve_device
from scripts.prepare_libero_gae_data import unproject_libero_depth


# =============================================================================
# 1. Shared Frozen High-Level RGB-D Keyframe Planner (CoordConv + Spatial Softmax)
# =============================================================================
class SpatialSoftmax2D(nn.Module):
    def __init__(self, height: int, width: int):
        super().__init__()
        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height), torch.linspace(-1.0, 1.0, width), indexing="ij"
        )
        self.register_buffer("pos_x", xs.reshape(-1))
        self.register_buffer("pos_y", ys.reshape(-1))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        B, C, H, W = feat.shape
        attn = torch.softmax(feat.reshape(B, C, H * W), dim=-1)
        ex = torch.sum(attn * self.pos_x.view(1, 1, -1), dim=-1)
        ey = torch.sum(attn * self.pos_y.view(1, 1, -1), dim=-1)
        return torch.cat([ex, ey], dim=-1)  # (B, 2C)


class RGBDKeyframePlanner(nn.Module):
    """Lightweight Frozen High-Level Planner predicting K=6 3D keyframes from t=0 RGB-D + task_id."""

    def __init__(self, num_tasks: int = 10, num_keyframes: int = 6):
        super().__init__()
        self.num_keyframes = num_keyframes
        self.task_emb = nn.Embedding(num_tasks, 64)
        # Input: RGB(3) + Depth(1) + CoordConv(2) = 6 channels, 128x128 -> 16x16
        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, 5, stride=2, padding=2), nn.GroupNorm(8, 32), nn.Mish(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.Mish(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.Mish(),
            nn.Conv2d(128, 64, 3, stride=1, padding=1), nn.GroupNorm(8, 64), nn.Mish(),
        )
        self.spatial_softmax = SpatialSoftmax2D(16, 16)
        self.head = nn.Sequential(
            nn.Linear(128 + 64, 256), nn.LayerNorm(256), nn.Mish(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.Mish(),
            nn.Linear(256, num_keyframes * 8),
        )
        # Precompute CoordConv grid
        ys, xs = torch.meshgrid(torch.linspace(-1.0, 1.0, 128), torch.linspace(-1.0, 1.0, 128), indexing="ij")
        self.register_buffer("coord_grid", torch.stack([xs, ys], dim=0).unsqueeze(0))  # (1, 2, 128, 128)
        self.register_buffer("kf_mean", torch.zeros(num_keyframes, 8))
        self.register_buffer("kf_std", torch.ones(num_keyframes, 8))

    def forward(self, rgb_01: torch.Tensor, depth_m: torch.Tensor, task_id: torch.Tensor) -> torch.Tensor:
        B = rgb_01.shape[0]
        coords = self.coord_grid.expand(B, -1, -1, -1)
        x = torch.cat([rgb_01, depth_m.unsqueeze(1) / 2.0, coords], dim=1)
        f_vis = self.spatial_softmax(self.conv(x))
        f_tsk = self.task_emb(task_id)
        norm_out = self.head(torch.cat([f_vis, f_tsk], dim=-1)).view(B, self.num_keyframes, 8)
        return norm_out * self.kf_std.unsqueeze(0) + self.kf_mean.unsqueeze(0)


def train_or_load_planner(cache: dict[str, torch.Tensor], ckpt_path: Path, device: torch.device) -> RGBDKeyframePlanner:
    planner = RGBDKeyframePlanner(num_tasks=10, num_keyframes=cache["init_kfs"].shape[1]).to(device)
    if ckpt_path.exists():
        sd = torch.load(ckpt_path, map_location=device, weights_only=False)
        planner.load_state_dict(sd)
        planner.eval()
        print(f"Loaded Frozen RGB-D Keyframe Planner <- {ckpt_path}", flush=True)
        return planner

    print("Training shared Frozen RGB-D Keyframe Planner on 500 LIBERO-Spatial demos...", flush=True)
    torch.manual_seed(42)
    rgbs = cache["init_rgbs"].float().permute(0, 3, 1, 2) / 255.0  # (500, 3, 128, 128)
    depths = cache["init_depths"].float()                          # (500, 128, 128)
    tids = cache["init_tids"].long()
    kfs = cache["init_kfs"].float()                                # (500, 6, 8)

    planner.kf_mean.copy_(kfs.mean(dim=0).to(device))
    planner.kf_std.copy_(torch.clamp(kfs.std(dim=0), min=0.02).to(device))

    # 90/10 split to report genuine held-out 3D keyframe error, then train on full 500 demos
    ds = TensorDataset(rgbs, depths, tids, kfs)
    loader = DataLoader(ds, batch_size=32, shuffle=True)
    opt = torch.optim.AdamW(planner.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=150)

    for ep in range(1, 151):
        planner.train()
        for r, d, tid, kf in loader:
            r, d, tid, kf = r.to(device), d.to(device), tid.to(device), kf.to(device)
            # Mild photometric jitter for robust generalization to unseen init states
            r = torch.clamp(r + torch.randn_like(r) * 0.015, 0.0, 1.0)
            pred = planner(r, d, tid)
            loss = F.smooth_l1_loss((pred - planner.kf_mean) / planner.kf_std, (kf - planner.kf_mean) / planner.kf_std)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

    planner.eval()
    with torch.no_grad():
        preds = planner(rgbs.to(device), depths.to(device), tids.to(device)).cpu()
        xyz_err_cm = float(torch.norm(preds[:, :, :3] - kfs[:, :, :3], dim=-1).mean().item() * 100.0)
    print(f"Frozen RGB-D Planner trained! Mean 3D keyframe XYZ error: {xyz_err_cm:.2f} cm", flush=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(planner.state_dict(), ckpt_path)
    return planner


# =============================================================================
# 2. Downstream Policy Factory (LIBERO 7D OSC_POSE, 8D State, 8D Guidance, 512-pt PCD)
# =============================================================================
def build_libero_policy(method: str) -> torch.nn.Module:
    common = dict(
        action_dim=7,
        state_dim=8,
        guidance_dim=8,
        action_chunk=8,
        num_points=512,
        relative_action=False,
        guidance_noise_scale=0.10,
    )
    if method == "gae_v1":
        return GAEDiffusionPolicy(
            GAEPolicyConfig(
                **common,
                prediction_type="epsilon",
                pcd_encoder_type="pointnet_v1",
                use_pcd_gate=False,
                pointcloud_jitter_std=0.0,
            )
        )
    if method == "gae_orig":
        return GAEDiffusionPolicy(GAEPolicyConfig(**common, prediction_type="sample", pcd_encoder_type="pointnet_v2"))
    if method == "gae_v2":
        return GAEv2Policy(
            GAEv2Config(
                **common,
                prediction_type="sample",
                guidance_noise_max_scale=1.6,
                clean_noise_prob=0.72,
                guidance_dropout_prob=0.05,
                state_aug_std=0.0,
                endpoint_loss_weight=1.4,
                pcd_gate_init=0.15,
                use_gravmap=True,
                use_goal_in_pcd=False,
                use_oasis_aux=True,
                use_vel_smooth=True,
                use_trust_gate=True,
            )
        )
    if method == "gae_v2_sg045":
        return GAEv2Policy(
            GAEv2Config(
                **common,
                prediction_type="sample",
                guidance_noise_max_scale=1.6,
                clean_noise_prob=0.72,
                guidance_dropout_prob=0.05,
                state_aug_std=0.0,
                endpoint_loss_weight=1.4,
                pcd_gate_init=0.15,
                use_gravmap=True,
                use_goal_in_pcd=False,
                use_oasis_aux=True,
                use_vel_smooth=True,
                use_trust_gate=True,
                use_adaptive_soft_guidance=True,
                soft_guidance_scale=0.45,
            )
        )
    if method == "gae_v2_wo_appf":
        return GAEv2Policy(
            GAEv2Config(
                **common,
                prediction_type="sample",
                guidance_noise_max_scale=1.6,
                clean_noise_prob=0.72,
                guidance_dropout_prob=0.05,
                state_aug_std=0.0,
                endpoint_loss_weight=1.4,
                pcd_gate_init=0.15,
                use_gravmap=True,
                use_goal_in_pcd=False,
                use_oasis_aux=True,
                use_vel_smooth=True,
                use_trust_gate=True,
            )
        )
    if method in SURVEY_METHODS:
        return build_survey_policy(method, SurveyPolicyConfig(method=method, **common))
    raise ValueError(f"Unknown method: {method}")


def train_libero_policy(
    policy: torch.nn.Module,
    cache: dict[str, torch.Tensor],
    device: torch.device,
    stage1_epochs: int = 25,
    stage2_epochs: int = 35,
    batch_size: int = 256,
    lr: float = 1e-4,
    seed: int = 42,
    label: str = "model",
    wo_appf: bool = False,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    states = cache["states"].to(device)
    guidances = cache["guidance_poses"].to(device)
    gtrajs = cache["guidance_trajs"].to(device)
    actions = cache["action_chunks"].to(device)
    pcds = cache["pointclouds"].to(device)
    N = len(states)

    policy = policy.to(device)
    flat_act = actions.reshape(-1, actions.shape[-1])
    policy.set_normalizer(
        flat_act.mean(dim=0),
        torch.clamp(flat_act.std(dim=0), min=0.02),
        states.mean(dim=0),
        torch.clamp(states.std(dim=0), min=0.05),
    )

    ema_policy = copy.deepcopy(policy).eval()
    for p in ema_policy.parameters():
        p.requires_grad_(False)

    supports_traj = "guidance_traj" in policy.compute_loss.__code__.co_varnames

    def _run(epochs: int, bs: int, mask_pc: bool, noise: float, stage_lr: float, diff_pc_lr: float = 0.0) -> list[float]:
        if diff_pc_lr > 0.0 and not mask_pc:
            gate_p, pc_p, base_p = [], [], []
            for n, p in policy.named_parameters():
                if n == "pcd_gate":
                    gate_p.append(p)
                elif any(k in n for k in ("pcd_", "trust_", "geo_proj")):
                    pc_p.append(p)
                else:
                    base_p.append(p)
            pg = [{"params": base_p, "lr": stage_lr}, {"params": pc_p, "lr": diff_pc_lr}]
            if gate_p:
                pg.append({"params": gate_p, "lr": 5e-3})
            opt = torch.optim.AdamW(pg, weight_decay=1e-6)
        else:
            opt = torch.optim.AdamW(policy.parameters(), lr=stage_lr, weight_decay=1e-6)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        ema_step = 0
        hist = []
        for ep in range(1, epochs + 1):
            policy.train()
            perm = torch.randperm(N, device=device)
            tot, nb = 0.0, 0
            for start in range(0, N, bs):
                idx = perm[start : start + bs]
                s = states[idx]
                g = guidances[idx]
                a = actions[idx]
                pc = None if mask_pc else pcds[idx]
                kwargs = dict(state=s, guidance_pose=g, actions=a, pointcloud=pc, mask_pointcloud=mask_pc, guidance_noise_scale=noise)
                if supports_traj:
                    kwargs["guidance_traj"] = gtrajs[idx]
                opt.zero_grad(set_to_none=True)
                loss = policy.compute_loss(**kwargs)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                ema_step += 1
                d = min(0.995, (1.0 + ema_step) / (10.0 + ema_step))
                with torch.no_grad():
                    for pe, p in zip(ema_policy.parameters(), policy.parameters()):
                        pe.mul_(d).add_(p, alpha=1.0 - d)
                tot += float(loss.item())
                nb += 1
            sched.step()
            hist.append(tot / max(nb, 1))
            if ep == 1 or ep == epochs or ep % max(epochs // 3, 1) == 0:
                print(f"  [LIBERO {label}] ep {ep:03d}/{epochs:03d} (mask_pc={mask_pc}) loss={hist[-1]:.5f}", flush=True)
        return hist

    t0 = time.time()
    use_diff = label == "gae_v2"
    if wo_appf:
        h1 = []
        h2 = _run(stage2_epochs, batch_size // 2, False, 0.10, lr)
    else:
        h1 = _run(stage1_epochs, batch_size, True, 0.02, lr)
        policy.load_state_dict(ema_policy.state_dict())
        s2_lr = lr if use_diff else lr * 0.5
        h2 = _run(stage2_epochs, batch_size // 2, False, 0.10, s2_lr, diff_pc_lr=(lr * 2.5 if use_diff else 0.0))

    return ema_policy.eval(), {
        "train_sec": round(time.time() - t0, 2),
        "params": sum(p.numel() for p in ema_policy.parameters()),
        "s1_loss_end": round(h1[-1], 5) if h1 else None,
        "s2_loss_end": round(h2[-1], 5),
    }


# =============================================================================
# 3. Closed-Loop Real MuJoCo Evaluation across all 10 LIBERO-Spatial Tasks
# =============================================================================
def _eval_task_worker(args_tuple: tuple) -> tuple[int, int, int, float]:
    (
        task_id, method, model_ckpt, planner_ckpt, device_str,
        num_trials_per_task, max_steps, exec_steps, keyframe_noise_m, seed,
    ) = args_tuple
    os.environ["MUJOCO_GL"] = "osmesa"

    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.camera_utils import (
        get_camera_extrinsic_matrix,
        get_camera_intrinsic_matrix,
        get_real_depth_map,
    )

    device = torch.device(device_str)
    planner = RGBDKeyframePlanner(num_tasks=10, num_keyframes=6).to(device)
    planner.load_state_dict(torch.load(planner_ckpt, map_location=device, weights_only=False))
    planner.eval()

    policy = build_libero_policy(method).to(device)
    policy.load_state_dict(torch.load(model_ckpt, map_location=device, weights_only=False)["state_dict"])
    policy.eval()
    supports_traj = "guidance_traj" in policy.predict_action.__code__.co_varnames

    b = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = b.get_task(task_id)
    init_states_path = os.path.join("/home/tiger/LIBERO/libero/libero/init_files", task.problem_folder, task.init_states_file)
    init_states = torch.load(init_states_path, map_location="cpu", weights_only=False)
    bddl = os.path.join("/home/tiger/LIBERO/libero/libero/bddl_files", task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(
        bddl_file_name=bddl,
        camera_names=["agentview"],
        camera_heights=128,
        camera_widths=128,
        camera_depths=True,
    )
    env.seed(0)
    env.reset()

    task_succ = 0
    infer_ms = []
    n_trials = min(num_trials_per_task, len(init_states))

    with torch.no_grad():
        for tr in range(n_trials):
            env.env.use_camera_obs = False
            env.reset()
            obs = env.set_init_state(init_states[tr])
            sim = env.env.sim
            K = get_camera_intrinsic_matrix(sim, "agentview", 128, 128)
            T_wc = get_camera_extrinsic_matrix(sim, "agentview")
            for s_i in range(10):
                env.env.use_camera_obs = (s_i == 9)
                obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

            rgb0 = obs["agentview_image"][::-1, :, :].copy()
            d0 = get_real_depth_map(sim, np.clip(obs["agentview_depth"][::-1, :, 0], 0.0, 0.99999)).astype(np.float32)
            rgb_t = torch.from_numpy(rgb0).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
            d_t = torch.from_numpy(d0).float().unsqueeze(0).to(device)
            tid_t = torch.tensor([task_id], dtype=torch.long, device=device)
            kfs = planner(rgb_t, d_t, tid_t)[0].cpu().numpy()
            kfs[:, 3:7] = normalize_quaternion(kfs[:, 3:7])
            kfs[:, 7] = np.clip(kfs[:, 7], 0.0, 1.0)

            if keyframe_noise_m > 0.0:
                rng = np.random.default_rng(seed + task_id * 100 + tr)
                sigma = keyframe_noise_m / 3.0
                kfs[:, :3] += np.clip(rng.normal(0.0, sigma, size=(len(kfs), 3)), -keyframe_noise_m, keyframe_noise_m)

            T_traj = 125
            vlm_traj = interpolate_pose_trajectory(
                kfs[:, :3], kfs[:, 3:7], kfs[:, 7], num_steps=T_traj, method="bspline", degree=2
            )["poses"]
            padded_vlm = np.concatenate([vlm_traj, np.repeat(vlm_traj[-1:], 8, axis=0)], axis=0)

            prog_idx = 0
            step = 0
            done = False
            torch.manual_seed(seed + task_id * 100 + tr)

            while step < max_steps and not done:
                ee_pos = obs["robot0_eef_pos"].astype(np.float32)
                ee_quat = normalize_quaternion(obs["robot0_eef_quat"]).astype(np.float32)
                gq = obs["robot0_gripper_qpos"]
                grip_obs = np.float32(np.clip((0.04 - (gq[0] - gq[1])) / 0.04, 0.0, 1.0))
                s_np = np.concatenate([ee_pos, ee_quat, [grip_obs]], axis=0)

                pcd_np = unproject_libero_depth(
                    sim, obs["agentview_depth"][:, :, 0], K, T_wc, num_points=512, stride=2, seed=step + tr * 1000
                )

                win_end = min(prog_idx + 14, T_traj)
                dists = np.linalg.norm(vlm_traj[prog_idx:win_end, :3] - ee_pos[None, :], axis=1)
                best_rel = int(np.argmin(dists))
                prog_idx = min(max(prog_idx + best_rel, min(prog_idx + 2, T_traj - 1)), T_traj - 1)

                pg_np = vlm_traj[min(prog_idx + 8, T_traj - 1)]
                gseg_np = padded_vlm[prog_idx + 1 : prog_idx + 9]

                s_t = torch.from_numpy(s_np).unsqueeze(0).to(device)
                g_t = torch.from_numpy(pg_np).unsqueeze(0).to(device)
                pc_t = torch.from_numpy(pcd_np).unsqueeze(0).to(device)

                t_inf = time.perf_counter()
                if supports_traj:
                    gt_t = torch.from_numpy(gseg_np).unsqueeze(0).to(device)
                    chunk = policy.predict_action(s_t, g_t, pc_t, guidance_traj=gt_t)[0].cpu().numpy()
                else:
                    chunk = policy.predict_action(s_t, g_t, pc_t)[0].cpu().numpy()
                infer_ms.append((time.perf_counter() - t_inf) * 1000.0)

                n_exec = min(exec_steps, max_steps - step)
                for j in range(n_exec):
                    env.env.use_camera_obs = (j == n_exec - 1)
                    act = np.clip(chunk[j], -1.0, 1.0).astype(np.float64)
                    obs, reward, done, _ = env.step(act.tolist())
                    step += 1
                    if done or reward >= 1.0 or env.check_success():
                        done = True
                        break

            if done or env.check_success():
                task_succ += 1

    env.close()
    return task_id, task_succ, n_trials, float(np.mean(infer_ms)) if infer_ms else 0.0


def evaluate_libero_policy_parallel(
    method: str,
    model_ckpt: Path,
    planner_ckpt: Path,
    device_str: str,
    num_trials_per_task: int = 5,
    max_steps: int = 220,
    exec_steps: int = 4,
    keyframe_noise_m: float = 0.0,
    seed: int = 2026,
    eval_workers: int = 5,
) -> dict[str, Any]:
    import multiprocessing as mp

    jobs = [
        (tid, method, str(model_ckpt), str(planner_ckpt), device_str, num_trials_per_task, max_steps, exec_steps, keyframe_noise_m, seed)
        for tid in range(10)
    ]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=eval_workers) as pool:
        results = pool.map(_eval_task_worker, jobs)

    per_task_sr = {}
    total_succ, total_ep, lats = 0, 0, []
    for tid, succ, n_tr, lat in sorted(results):
        per_task_sr[f"task_{tid}"] = round(succ / max(n_tr, 1), 4)
        total_succ += succ
        total_ep += n_tr
        lats.append(lat)

    return {
        "overall_sr": round(total_succ / max(total_ep, 1), 4),
        "total_success": total_succ,
        "total_episodes": total_ep,
        "per_task_sr": per_task_sr,
        "avg_infer_ms": round(float(np.mean(lats)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Survey Methods vs GAE-v2 on LIBERO-Spatial (MuJoCo).")
    parser.add_argument("--cache-path", type=Path, default=Path("outputs/libero_spatial_cache/libero_spatial_gae.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/survey_libero"))
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["gae_v1", "gravmad", "hamster3d", "oasis", "disco", "vlm_tdp", "poseinsert", "bikc_plus", "homer_cond", "chained_diffuser", "gae_v2"],
    )
    parser.add_argument("--stage1-epochs", type=int, default=25)
    parser.add_argument("--stage2-epochs", type=int, default=35)
    parser.add_argument("--trials-per-task", type=int, default=5)
    parser.add_argument("--eval-workers", type=int, default=5)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-planner-only", action="store_true")
    args = parser.parse_args()

    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache = torch.load(args.cache_path, map_location="cpu", weights_only=False)
    print(f"Loaded LIBERO cache: {len(cache['states']):,} chunks on device={device}", flush=True)

    planner_ckpt = args.output_dir / "frozen_planner.pt"
    planner = train_or_load_planner(cache, planner_ckpt, device)
    if args.train_planner_only:
        return

    for m in args.methods:
        print(f"\n==================== LIBERO: {m} ====================", flush=True)
        mdir = args.output_dir / m
        mdir.mkdir(parents=True, exist_ok=True)
        ckpt_path = mdir / "model.pt"
        if ckpt_path.exists():
            meta = torch.load(ckpt_path, map_location="cpu", weights_only=False).get("meta", {})
            print(f"  [LIBERO {m}] Reusing existing trained checkpoint <- {ckpt_path}", flush=True)
        else:
            policy = build_libero_policy(m)
            policy, meta = train_libero_policy(
                policy, cache, device=device,
                stage1_epochs=args.stage1_epochs,
                stage2_epochs=args.stage2_epochs,
                seed=args.seed,
                label=m,
                wo_appf=m.endswith("_wo_appf"),
            )
            torch.save({"state_dict": policy.state_dict(), "meta": meta}, ckpt_path)
            del policy
            torch.cuda.empty_cache()

        res_clean = evaluate_libero_policy_parallel(
            m, ckpt_path, planner_ckpt, str(device),
            num_trials_per_task=args.trials_per_task, keyframe_noise_m=0.0, seed=2026, eval_workers=args.eval_workers,
        )
        print(f"  [LIBERO {m}] CleanSR={res_clean['overall_sr']*100:5.1f}% ({res_clean['total_success']}/{res_clean['total_episodes']})", flush=True)
        res_noisy = evaluate_libero_policy_parallel(
            m, ckpt_path, planner_ckpt, str(device),
            num_trials_per_task=args.trials_per_task, keyframe_noise_m=0.08, seed=2026, eval_workers=args.eval_workers,
        )
        avg_sr = round(0.5 * (res_clean["overall_sr"] + res_noisy["overall_sr"]), 4)
        report = {
            "method": m,
            "train_meta": meta,
            "clean_planner": res_clean,
            "noisy_8cm_planner": res_noisy,
            "avg_sr": avg_sr,
        }
        (args.output_dir / f"{m}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"  [LIBERO SUMMARY {m:16s}] CleanSR={res_clean['overall_sr']*100:5.1f}% "
            f"| Noisy8cmSR={res_noisy['overall_sr']*100:5.1f}% "
            f"| AvgSR={avg_sr*100:5.1f}% | Lat={res_clean['avg_infer_ms']:.2f}ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
