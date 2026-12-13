#!/usr/bin/env python3
"""Reproduce & Benchmark Survey Pose-Guided Action Methods vs GAE on TabletopGAEEnv.

Runs strictly apples-to-apples APPF training & evaluation across:
  - vlm_ik, gae_orig (ICML 2026), gravmad, hamster3d, oasis, disco,
    vlm_tdp, poseinsert, bikc_plus, homer_cond, chained_diffuser, gae_v2
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from gae.baselines.survey_models import SURVEY_METHODS, SurveyPolicyConfig, build_survey_policy
from gae.eval.metrics import compute_trajectory_metrics
from gae.interface.spline import interpolate_pose_trajectory, sample_guidance_poses
from gae.policy.diffusion_policy import GAEDiffusionPolicy, GAEPolicyConfig
from gae.policy.ik_baseline import VLMIKBaseline
from gae.sim.tabletop_env import TabletopGAEEnv, TaskEpisode
from gae.training.appf_trainer import resolve_device
from gae.vlm.planner import OracleVLMPlanner


class RichTrajectoryDataset(Dataset):
    """Dataset providing state, single guidance pose P_g, lookahead guidance trajectory, actions, and pointcloud."""

    def __init__(
        self,
        states: np.ndarray,
        guidance_poses: np.ndarray,
        guidance_trajs: np.ndarray,
        action_chunks: np.ndarray,
        pointclouds: Optional[np.ndarray] = None,
    ):
        self.states = torch.as_tensor(states, dtype=torch.float32)
        self.guidance_poses = torch.as_tensor(guidance_poses, dtype=torch.float32)
        self.guidance_trajs = torch.as_tensor(guidance_trajs, dtype=torch.float32)
        self.action_chunks = torch.as_tensor(action_chunks, dtype=torch.float32)
        self.pointclouds = (
            torch.as_tensor(pointclouds, dtype=torch.float32) if pointclouds is not None else None
        )

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {
            "state": self.states[idx],
            "guidance_pose": self.guidance_poses[idx],
            "guidance_traj": self.guidance_trajs[idx],
            "actions": self.action_chunks[idx],
        }
        if self.pointclouds is not None:
            item["pointcloud"] = self.pointclouds[idx]
        return item


def build_rich_appf_datasets(
    num_stage1_episodes: int = 260,
    num_stage2_episodes: int = 80,
    num_steps: int = 40,
    action_chunk: int = 8,
    num_points: int = 512,
    seed: int = 42,
) -> tuple[RichTrajectoryDataset, RichTrajectoryDataset]:
    """Build identical APPF datasets as `build_appf_datasets` plus H-step lookahead guidance trajectories."""
    env = TabletopGAEEnv(seed=seed)
    rng = np.random.default_rng(seed + 101)

    def _collect(n_ep: int, include_pcd: bool, cluttered_only: bool) -> RichTrajectoryDataset:
        states, guidances, g_trajs, chunks, pcds = [], [], [], [], []
        for ep_idx in range(n_ep):
            is_cluttered = True if cluttered_only else bool(ep_idx % 2 == 0)
            ep = env.sample_episode(num_steps=num_steps, cluttered=is_cluttered, rng=rng)
            if include_pcd:
                vlm_traj = interpolate_pose_trajectory(
                    ep.vlm_waypoints,
                    np.tile(ep.target_quat, (len(ep.vlm_waypoints), 1)),
                    ep.vlm_grippers,
                    num_steps=num_steps,
                    method="bspline",
                )["poses"]
                pcd = env.sample_scene_pointcloud(ep, num_points=num_points, seed=seed * 10000 + ep_idx)
            else:
                vlm_traj = ep.expert_poses
                pcd = None

            T = len(ep.expert_poses)
            padded_expert = np.concatenate(
                [ep.expert_poses, np.repeat(ep.expert_poses[-1:], action_chunk, axis=0)], axis=0
            )
            padded_vlm = np.concatenate(
                [vlm_traj, np.repeat(vlm_traj[-1:], action_chunk, axis=0)], axis=0
            )
            step_stride = 1 if include_pcd else 2
            for t in range(0, T - 1, step_stride):
                s_t = ep.expert_poses[t].copy()
                s_t[:3] += rng.normal(0.0, 0.012, size=3).astype(np.float32)
                p_g = sample_guidance_poses(vlm_traj, current_step=t, stride=action_chunk)
                g_seg = padded_vlm[t + 1 : t + 1 + action_chunk].copy()
                act_chunk = padded_expert[t + 1 : t + 1 + action_chunk].copy()

                states.append(s_t)
                guidances.append(p_g)
                g_trajs.append(g_seg)
                chunks.append(act_chunk)
                if include_pcd and pcd is not None:
                    pcds.append(pcd)

        return RichTrajectoryDataset(
            states=np.asarray(states, dtype=np.float32),
            guidance_poses=np.asarray(guidances, dtype=np.float32),
            guidance_trajs=np.asarray(g_trajs, dtype=np.float32),
            action_chunks=np.asarray(chunks, dtype=np.float32),
            pointclouds=np.asarray(pcds, dtype=np.float32) if include_pcd else None,
        )

    return _collect(num_stage1_episodes, False, False), _collect(num_stage2_episodes, True, True)


def _fit_normalizer(policy: torch.nn.Module, ds: RichTrajectoryDataset) -> None:
    states = ds.states
    actions = ds.action_chunks
    if policy.cfg.relative_action and states.shape[-1] == actions.shape[-1]:
        raw_act = actions - states.unsqueeze(1)
        if policy.cfg.action_dim == 8:
            raw_act[..., 7] = actions[..., 7]
        elif policy.cfg.action_dim == 16:
            raw_act[..., 7] = actions[..., 7]
            raw_act[..., 15] = actions[..., 15]
    else:
        raw_act = actions
    flat_act = raw_act.reshape(-1, raw_act.shape[-1])
    act_mean = flat_act.mean(dim=0)
    act_std = torch.clamp(flat_act.std(dim=0), min=0.02)
    state_mean = states.mean(dim=0)
    state_std = torch.clamp(states.std(dim=0), min=0.05)
    policy.set_normalizer(act_mean, act_std, state_mean, state_std)


def train_policy_appf(
    policy: torch.nn.Module,
    ds_stage1: RichTrajectoryDataset,
    ds_stage2: RichTrajectoryDataset,
    device: torch.device,
    stage1_epochs: int = 45,
    stage2_epochs: int = 45,
    stage1_batch_size: int = 256,
    stage2_batch_size: int = 64,
    lr: float = 1e-4,
    stage1_noise: float = 0.02,
    stage2_noise: float = 0.10,
    seed: int = 42,
    label: str = "model",
    wo_appf: bool = False,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Train any policy with APPF two-stage (or single-stage w/o APPF) and return converged EMA weights."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    policy = policy.to(device)
    _fit_normalizer(policy, ds_stage2 if wo_appf else ds_stage1)
    ema_policy = copy.deepcopy(policy).eval()
    for p in ema_policy.parameters():
        p.requires_grad_(False)

    def _run_stage(
        ds: RichTrajectoryDataset, epochs: int, bs: int, mask_pc: bool, noise: float, stage_lr: float, diff_pc_lr: float = 0.0
    ) -> list[float]:
        loader = DataLoader(ds, batch_size=min(bs, len(ds)), shuffle=True, drop_last=False)
        if diff_pc_lr > 0.0 and not mask_pc:
            gate_params, pc_params, base_params = [], [], []
            for name, p in policy.named_parameters():
                if name == "pcd_gate":
                    gate_params.append(p)
                elif any(k in name for k in ("pcd_", "trust_", "geo_proj")):
                    pc_params.append(p)
                else:
                    base_params.append(p)
            param_groups = [
                {"params": base_params, "lr": stage_lr},
                {"params": pc_params, "lr": diff_pc_lr},
            ]
            if gate_params:
                param_groups.append({"params": gate_params, "lr": 5e-3})
            opt = torch.optim.AdamW(param_groups, weight_decay=1e-6)
        else:
            opt = torch.optim.AdamW(policy.parameters(), lr=stage_lr, weight_decay=1e-6)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        ema_step = 0
        hist = []
        supports_traj = "guidance_traj" in policy.compute_loss.__code__.co_varnames
        for ep in range(1, epochs + 1):
            policy.train()
            tot, nb = 0.0, 0
            for batch in loader:
                s = batch["state"].to(device)
                g = batch["guidance_pose"].to(device)
                a = batch["actions"].to(device)
                pc = batch["pointcloud"].to(device) if ("pointcloud" in batch and not mask_pc) else None
                gt = batch["guidance_traj"].to(device) if supports_traj else None
                opt.zero_grad(set_to_none=True)
                kwargs = dict(
                    state=s, guidance_pose=g, actions=a, pointcloud=pc,
                    mask_pointcloud=mask_pc, guidance_noise_scale=noise,
                )
                if supports_traj:
                    kwargs["guidance_traj"] = gt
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
                print(f"  [{label}] ep {ep:03d}/{epochs:03d} (mask_pc={mask_pc}) loss={hist[-1]:.5f}", flush=True)
        return hist

    t0 = time.time()
    use_diff_lr = label.startswith("gae_opt") or label.startswith("gae_v2")
    if wo_appf:
        h2 = _run_stage(ds_stage2, stage2_epochs, stage2_batch_size, False, stage2_noise, lr)
        h1 = []
    else:
        h1 = _run_stage(ds_stage1, stage1_epochs, stage1_batch_size, True, stage1_noise, lr)
        policy.load_state_dict(ema_policy.state_dict())
        s2_lr = lr if (label.startswith("gae_v2_p") or label.startswith("gae_v2_g") or label.startswith("gae_v2_best")) else lr * 0.5
        h2 = _run_stage(
            ds_stage2, stage2_epochs, stage2_batch_size, False, stage2_noise, s2_lr,
            diff_pc_lr=(lr * 2.5 if use_diff_lr else 0.0),
        )

    meta = {
        "train_sec": round(time.time() - t0, 2),
        "params": sum(p.numel() for p in ema_policy.parameters()),
        "s1_loss_end": round(h1[-1], 5) if h1 else None,
        "s2_loss_end": round(h2[-1], 5),
    }
    return ema_policy.eval(), meta


@torch.no_grad()
def rollout_batch_rich(
    env: TabletopGAEEnv,
    episodes: list[TaskEpisode],
    camera_name: str,
    policy: Optional[torch.nn.Module],
    ik_baseline: Optional[VLMIKBaseline],
    depth_noise_m: float = 0.0,
    interpolation: str = "bspline",
    seed: int = 2026,
    action_chunk: int = 8,
    exec_steps: int = 4,
    num_steps: int = 40,
) -> tuple[list[dict], float]:
    """Identical closed-loop protocol to `eval_gae_benchmark.py`, also supplying lookahead guidance_traj."""
    B = len(episodes)
    cam = env.cameras[camera_name]

    vlm_trajs, padded_vlm_trajs, pcds = [], [], []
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
        traj = plan.to_base_trajectory(
            intrinsics=cam.intrinsics,
            img_w=cam.width,
            img_h=cam.height,
            cam_to_base=cam.cam_to_base,
            num_steps=num_steps,
            interpolation=interpolation,
        )["poses"]
        vlm_trajs.append(traj)
        padded_vlm_trajs.append(np.concatenate([traj, np.repeat(traj[-1:], action_chunk, axis=0)], axis=0))
        pcds.append(env.sample_scene_pointcloud(ep, num_points=512, depth_noise_max=depth_noise_m, seed=seed + 5000 + i))

    states = np.stack([ep.expert_poses[0].copy() for ep in episodes], axis=0)
    executed = [[states[i].copy()] for i in range(B)]
    pcd_batch = np.stack(pcds, axis=0)

    supports_traj = False
    if policy is not None:
        dev = next(policy.parameters()).device
        pc_t = torch.from_numpy(pcd_batch).to(dev)
        torch.manual_seed(seed)
        supports_traj = "guidance_traj" in policy.predict_action.__code__.co_varnames

    infer_times_ms = []
    step = 0
    while step < num_steps - 1:
        pg_batch = np.stack(
            [sample_guidance_poses(vlm_trajs[i], current_step=step, stride=action_chunk) for i in range(B)], axis=0
        )
        gtraj_batch = np.stack(
            [padded_vlm_trajs[i][step + 1 : step + 1 + action_chunk] for i in range(B)], axis=0
        )
        if policy is not None:
            s_t = torch.from_numpy(states).to(dev)
            g_t = torch.from_numpy(pg_batch).to(dev)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t_inf = time.perf_counter()
            if supports_traj:
                gt_t = torch.from_numpy(gtraj_batch).to(dev)
                chunks = policy.predict_action(s_t, g_t, pc_t, guidance_traj=gt_t).cpu().numpy()
            else:
                chunks = policy.predict_action(s_t, g_t, pc_t).cpu().numpy()
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            infer_times_ms.append((time.perf_counter() - t_inf) * 1000.0)
        else:
            assert ik_baseline is not None
            t_inf = time.perf_counter()
            chunks = np.stack([ik_baseline.predict_action(states[i], pg_batch[i]) for i in range(B)], axis=0)
            infer_times_ms.append((time.perf_counter() - t_inf) * 1000.0)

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
    return results, float(np.mean(infer_times_ms))


def aggregate(results: list[dict]) -> dict[str, float]:
    keys = [
        "success", "grasped", "placed", "collided",
        "min_obj_dist", "final_goal_dist",
        "cover_f1", "dtw", "frechet", "hausdorff", "mean_orth_dist", "lcss_sim",
    ]
    return {k: round(float(np.mean([float(r[k]) for r in results])), 4) for k in keys}


def build_method(method_name: str, guidance_noise: float = 0.10) -> Optional[torch.nn.Module]:
    if method_name == "vlm_ik":
        return None
    if method_name == "gae_v1":
        # Exact original ICML 2026 GAE paper specification
        return GAEDiffusionPolicy(
            GAEPolicyConfig(
                prediction_type="epsilon",
                pcd_encoder_type="pointnet_v1",
                use_pcd_gate=False,
                pointcloud_jitter_std=0.0,
                guidance_noise_scale=guidance_noise,
            )
        )
    if method_name == "gae_orig":
        return GAEDiffusionPolicy(GAEPolicyConfig(guidance_noise_scale=guidance_noise))
    if method_name == "gae_v2":
        from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
        return GAEv2Policy(GAEv2Config(guidance_noise_scale=guidance_noise))
    if method_name == "exp_a":
        from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
        return GAEv2Policy(GAEv2Config(
            guidance_noise_scale=guidance_noise, guidance_noise_max_scale=1.8, guidance_dropout_prob=0.10,
            use_gravmap=False, use_oasis_aux=False, use_vel_smooth=False, use_trust_gate=False,
        ))
    if method_name == "exp_b":
        from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
        return GAEv2Policy(GAEv2Config(
            guidance_noise_scale=guidance_noise, guidance_noise_max_scale=1.8, guidance_dropout_prob=0.10,
            use_gravmap=True, use_oasis_aux=False, use_vel_smooth=False, use_trust_gate=False,
        ))
    if method_name == "exp_c":
        from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
        return GAEv2Policy(GAEv2Config(
            guidance_noise_scale=guidance_noise, guidance_noise_max_scale=1.8, guidance_dropout_prob=0.10,
            use_gravmap=True, use_oasis_aux=True, use_vel_smooth=True, use_trust_gate=False,
        ))
    if method_name == "exp_d":
        from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
        return GAEv2Policy(GAEv2Config(
            guidance_noise_scale=guidance_noise, guidance_noise_max_scale=1.8, guidance_dropout_prob=0.10,
            use_gravmap=True, use_oasis_aux=True, use_vel_smooth=True, use_trust_gate=True,
        ))
    if method_name == "gae_opt_a":
        from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
        return GAEv2Policy(GAEv2Config(
            guidance_noise_scale=guidance_noise, guidance_noise_max_scale=2.0, clean_noise_prob=0.75,
            guidance_dropout_prob=0.0, use_gravmap=True, use_oasis_aux=True, use_vel_smooth=True, use_trust_gate=True,
        ))
    if method_name == "gae_opt_b":
        from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
        return GAEv2Policy(GAEv2Config(
            guidance_noise_scale=guidance_noise, guidance_noise_max_scale=2.2, clean_noise_prob=0.65,
            guidance_dropout_prob=0.05, use_gravmap=True, use_oasis_aux=True, use_vel_smooth=True, use_trust_gate=True,
        ))
    if method_name == "gae_opt_c":
        from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
        return GAEv2Policy(GAEv2Config(
            prediction_type="flow",
            guidance_noise_scale=guidance_noise, guidance_noise_max_scale=2.0, clean_noise_prob=0.75,
            guidance_dropout_prob=0.0, use_gravmap=True, use_oasis_aux=True, use_vel_smooth=True, use_trust_gate=True,
        ))
    if method_name == "gae_v2_p1":
        from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
        return GAEv2Policy(GAEv2Config(
            guidance_noise_scale=guidance_noise, guidance_noise_max_scale=2.5, clean_noise_prob=0.70,
            guidance_dropout_prob=0.05, state_aug_std=0.015, endpoint_loss_weight=1.0,
        ))
    if method_name == "gae_v2_p2":
        from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
        return GAEv2Policy(GAEv2Config(
            guidance_noise_scale=guidance_noise, guidance_noise_max_scale=2.5, clean_noise_prob=0.70,
            guidance_dropout_prob=0.05, state_aug_std=0.015, endpoint_loss_weight=1.6,
        ))
    if method_name == "gae_v2_p3":
        from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
        return GAEv2Policy(GAEv2Config(
            guidance_noise_scale=guidance_noise, guidance_noise_max_scale=2.8, clean_noise_prob=0.50,
            guidance_dropout_prob=0.10, state_aug_std=0.018, endpoint_loss_weight=1.6,
        ))
    if method_name == "gae_v2_g1":
        from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
        return GAEv2Policy(GAEv2Config(
            guidance_noise_scale=guidance_noise, guidance_noise_max_scale=2.5, clean_noise_prob=0.70,
            guidance_dropout_prob=0.05, state_aug_std=0.012, endpoint_loss_weight=1.6, pcd_gate_init=0.20,
        ))
    if method_name == "gae_v2_g2":
        from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
        return GAEv2Policy(GAEv2Config(
            guidance_noise_scale=guidance_noise, guidance_noise_max_scale=3.0, clean_noise_prob=0.60,
            guidance_dropout_prob=0.10, state_aug_std=0.015, endpoint_loss_weight=1.6, pcd_gate_init=0.20,
        ))
    if method_name == "gae_v2_g3":
        from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
        return GAEv2Policy(GAEv2Config(
            guidance_noise_scale=guidance_noise, guidance_noise_max_scale=2.2, clean_noise_prob=0.80,
            guidance_dropout_prob=0.05, state_aug_std=0.010, endpoint_loss_weight=1.8, pcd_gate_init=0.20,
        ))
    if method_name == "gae_v2_best":
        from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
        return GAEv2Policy(GAEv2Config(
            guidance_noise_scale=guidance_noise, guidance_noise_max_scale=2.4, clean_noise_prob=0.80,
            guidance_dropout_prob=0.05, state_aug_std=0.0, endpoint_loss_weight=2.0, pcd_gate_init=0.20,
            use_goal_in_pcd=True,
        ))
    if method_name == "gae_v2_best_c85":
        from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
        return GAEv2Policy(GAEv2Config(
            guidance_noise_scale=guidance_noise, guidance_noise_max_scale=2.2, clean_noise_prob=0.85,
            guidance_dropout_prob=0.03, state_aug_std=0.0, endpoint_loss_weight=2.0, pcd_gate_init=0.20,
            use_goal_in_pcd=True,
        ))
    if method_name == "gae_v2_best_vpred":
        from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
        return GAEv2Policy(GAEv2Config(
            prediction_type="v_prediction",
            guidance_noise_scale=guidance_noise, guidance_noise_max_scale=2.4, clean_noise_prob=0.80,
            guidance_dropout_prob=0.05, state_aug_std=0.0, endpoint_loss_weight=2.0, pcd_gate_init=0.20,
            use_goal_in_pcd=True,
        ))
    if method_name == "gae_v2_sota":
        from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
        return GAEv2Policy(GAEv2Config(
            guidance_noise_scale=guidance_noise, guidance_noise_max_scale=1.6, clean_noise_prob=0.82,
            guidance_dropout_prob=0.0, state_aug_std=0.006, endpoint_loss_weight=1.5, pcd_gate_init=0.05,
            use_goal_in_pcd=False,
        ))
    if method_name == "gae_v2_sota_wo_appf":
        from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
        return GAEv2Policy(GAEv2Config(
            guidance_noise_scale=guidance_noise, guidance_noise_max_scale=1.6, clean_noise_prob=0.82,
            guidance_dropout_prob=0.0, state_aug_std=0.006, endpoint_loss_weight=1.5, pcd_gate_init=0.05,
            use_goal_in_pcd=False,
        ))
    if method_name == "gae_v2_sota2":
        from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy
        return GAEv2Policy(GAEv2Config(
            guidance_noise_scale=guidance_noise, guidance_noise_max_scale=1.8, clean_noise_prob=0.78,
            guidance_dropout_prob=0.02, state_aug_std=0.008, endpoint_loss_weight=1.6, pcd_gate_init=0.05,
            use_goal_in_pcd=False,
        ))
    if method_name in SURVEY_METHODS:
        return build_survey_policy(method_name, SurveyPolicyConfig(method=method_name, guidance_noise_scale=guidance_noise))
    raise ValueError(f"Unknown method: {method_name}")


def evaluate_method_full(
    method_name: str,
    policy: Optional[torch.nn.Module],
    env: TabletopGAEEnv,
    episodes: list[TaskEpisode],
    seed: int = 2026,
) -> dict[str, Any]:
    ik = VLMIKBaseline(action_chunk=8) if policy is None else None
    depth_res = {}
    latencies = []
    for noise_cm in (0, 1, 10, 50):
        r, lat = rollout_batch_rich(env, episodes, "front", policy, ik, depth_noise_m=noise_cm / 100.0, seed=seed)
        depth_res[f"{noise_cm}cm"] = aggregate(r)
        latencies.append(lat)

    view_res = {}
    for cam in ("front", "left_novel", "right_novel", "high_novel"):
        r, _ = rollout_batch_rich(env, episodes, cam, policy, ik, depth_noise_m=0.01, seed=seed)
        view_res[cam] = aggregate(r)

    interp_res = {}
    for interp in ("bspline", "linear"):
        r, _ = rollout_batch_rich(env, episodes, "front", policy, ik, depth_noise_m=0.01, interpolation=interp, seed=seed)
        interp_res[interp] = aggregate(r)

    return {
        "method": method_name,
        "depth_noise": depth_res,
        "novel_views": view_res,
        "interpolation": interp_res,
        "avg_batch40_infer_ms": round(float(np.mean(latencies)), 2),
        "mean_sr_all_noise": round(float(np.mean([depth_res[f"{c}cm"]["success"] for c in (0, 1, 10, 50)])), 4),
        "mean_sr_views": round(float(np.mean([view_res[c]["success"] for c in view_res])), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark survey baselines vs GAE on TabletopGAEEnv.")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["vlm_ik", "gae_orig", "gravmad", "hamster3d", "oasis", "disco", "vlm_tdp", "poseinsert", "bikc_plus", "homer_cond", "chained_diffuser"],
    )
    parser.add_argument("--stage1-episodes", type=int, default=260)
    parser.add_argument("--stage2-episodes", type=int, default=80)
    parser.add_argument("--stage1-epochs", type=int, default=45)
    parser.add_argument("--stage2-epochs", type=int, default=45)
    parser.add_argument("--num-eval-episodes", type=int, default=40)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/survey_tabletop"))
    args = parser.parse_args()

    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running on device={device} | methods={args.methods}", flush=True)

    ds1, ds2 = build_rich_appf_datasets(
        num_stage1_episodes=args.stage1_episodes,
        num_stage2_episodes=args.stage2_episodes,
        seed=args.seed,
    )
    eval_env = TabletopGAEEnv(seed=args.eval_seed)
    eval_episodes = [eval_env.sample_episode(num_steps=40, cluttered=True) for _ in range(args.num_eval_episodes)]

    for m in args.methods:
        print(f"\n==================== {m} ====================", flush=True)
        policy = build_method(m)
        meta: dict[str, Any] = {"params": 0, "train_sec": 0.0}
        if policy is not None:
            policy, meta = train_policy_appf(
                policy, ds1, ds2, device=device,
                stage1_epochs=args.stage1_epochs,
                stage2_epochs=args.stage2_epochs,
                seed=args.seed,
                label=m,
                wo_appf=m.endswith("_wo_appf"),
            )
            mdir = args.output_dir / m
            mdir.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": policy.state_dict(), "meta": meta}, mdir / "model.pt")

        report = evaluate_method_full(m, policy, eval_env, eval_episodes, seed=args.eval_seed)
        report["train_meta"] = meta
        out_path = args.output_dir / f"{m}.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        dn = report["depth_noise"]
        print(
            f"  [SUMMARY {m:16s}] "
            f"0cm={dn['0cm']['success']*100:5.1f}% (Coll={dn['0cm']['collided']*100:4.1f}%) | "
            f"1cm={dn['1cm']['success']*100:5.1f}% | "
            f"10cm={dn['10cm']['success']*100:5.1f}% | "
            f"50cm={dn['50cm']['success']*100:5.1f}% | "
            f"AvgNoiseSR={report['mean_sr_all_noise']*100:5.1f}% | "
            f"AvgViewSR={report['mean_sr_views']*100:5.1f}% | "
            f"CoverF1={dn['1cm']['cover_f1']:.3f} | "
            f"Lat={report['avg_batch40_infer_ms']:.1f}ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
