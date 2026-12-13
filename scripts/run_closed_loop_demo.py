#!/usr/bin/env python3
"""Closed-Loop Trajectory Update & Online Replanning Demo (Section 3.2, Eqs. 1-2).

Demonstrates GAE's asynchronous closed-loop replanning mechanism:
  1. Robot starts executing initial B-spline trajectory T_0(t) with Frozen GAE.
  2. At step t_2, the target goal shifts dynamically (simulating mid-execution perturbation
     or object slip), and the VLM asynchronously emits updated 3D waypoints P'.
  3. `ClosedLoopTrajectoryReplanner` selects merge waypoint k* via directional consistency
     (Eqs. 1-2), discards obsolete waypoints, and splices a C^1 position- and velocity-
     continuous transition spline into the active trajectory without halting execution.
  4. Executes closed-loop with `TemporalActionEnsembler` (and updated scene point cloud
     after the dynamic perturbation) so the robot lands accurately on the shifted goal.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from gae.interface.replanner import ClosedLoopTrajectoryReplanner
from gae.interface.spline import interpolate_pose_trajectory, sample_guidance_poses
from gae.policy.ik_baseline import VLMIKBaseline
from gae.policy.temporal_ensemble import TemporalActionEnsembler
from gae.sim.tabletop_env import TabletopGAEEnv
from gae.training.appf_trainer import load_gae_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GAE Closed-Loop Trajectory Replanning Demo.")
    parser.add_argument("--ckpt", type=Path, default=Path("outputs/gae_appf/gae_appf_frozen.pt"))
    parser.add_argument("--exec-steps", type=int, default=1)
    parser.add_argument("--ensemble-decay", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    env = TabletopGAEEnv(seed=args.seed)
    ep = env.sample_episode(num_steps=40, cluttered=True)

    # Initial VLM B-spline trajectory T_0(t)
    init_traj = interpolate_pose_trajectory(
        ep.vlm_waypoints,
        np.tile(ep.target_quat, (len(ep.vlm_waypoints), 1)),
        ep.vlm_grippers,
        num_steps=40,
        method="bspline",
    )

    # Simulate mid-execution dynamic goal shift at merge step t_2 = 16
    shifted_goal = ep.goal_pos + np.array([0.08, -0.06, 0.0], dtype=np.float32)
    ep_shifted = replace(ep, goal_pos=shifted_goal)
    updated_wps = ep.vlm_waypoints.copy()
    updated_wps[-1] = shifted_goal
    updated_wps[-2] = 0.5 * (ep.obj_pos + shifted_goal) + np.array([0.0, 0.0, 0.14], dtype=np.float32)

    replanner = ClosedLoopTrajectoryReplanner(transition_steps=8, remaining_steps_per_segment=8)
    merge_step = 16
    merged = replanner.merge(
        current_poses=init_traj["poses"],
        current_velocities=init_traj["velocities"],
        merge_step_idx=merge_step,
        new_waypoints_pos=updated_wps,
        new_waypoints_quat=np.tile(ep.target_quat, (len(updated_wps), 1)),
        new_waypoints_gripper=ep.vlm_grippers,
    )

    seam_pos_gap = float(np.linalg.norm(merged.merged_positions[0] - init_traj["positions"][merge_step]))
    full_plan_poses = np.concatenate([init_traj["poses"][:merge_step], merged.merged_poses], axis=0)

    print("=== GAE Closed-Loop Trajectory Update (Section 3.2, Eqs. 1-2) ===")
    print(f"Initial goal          : {np.round(ep.goal_pos, 3)}")
    print(f"Perturbed goal at t=16: {np.round(shifted_goal, 3)}")
    print(f"Selected merge wp k*  : {merged.selected_waypoint_idx} / {len(updated_wps)-1}")
    print(f"Directional score γ   : {merged.directional_score:+.4f} (> 0 means forward consistent)")
    print(f"Merge seam position Δ : {seam_pos_gap:.6f} m (C^0/C^1 smooth)")

    if args.ckpt.exists():
        policy, _ = load_gae_checkpoint(args.ckpt, device=args.device)
        dev = next(policy.parameters()).device
        pcd_init = torch.from_numpy(env.sample_scene_pointcloud(ep, num_points=512, seed=args.seed)[None]).to(dev)
        pcd_new = torch.from_numpy(env.sample_scene_pointcloud(ep_shifted, num_points=512, seed=args.seed)[None]).to(dev)

        state = full_plan_poses[0].copy()
        exec_pts = [state[:3].copy()]
        ensembler = TemporalActionEnsembler(action_chunk=8, action_dim=8, decay=args.ensemble_decay)
        torch.manual_seed(args.seed)

        # Hold final guidance for a few settle steps so closed-loop policy converges cleanly onto shifted goal
        total_steps = len(full_plan_poses) - 1 + 4
        for t in range(total_steps):
            p_g = sample_guidance_poses(full_plan_poses, current_step=min(t, len(full_plan_poses) - 1), stride=8)
            pcd_cur = pcd_init if t < merge_step else pcd_new
            chunk = policy.predict_action(
                torch.from_numpy(state[None, :]).to(dev),
                torch.from_numpy(p_g[None, :]).to(dev),
                pcd_cur,
            )[0].cpu().numpy()
            state = ensembler.update(chunk, step=t)
            exec_pts.append(state[:3].copy())

        exec_arr = np.asarray(exec_pts)
        err_shifted = float(np.linalg.norm(exec_arr[-1] - shifted_goal))
        collided = env.check_collision(exec_arr, ep.obstacle)
        print(
            f"Frozen GAE executed {len(exec_arr)} steps | Collision: {collided} | "
            f"Final error to shifted goal: {err_shifted*100:.2f} cm"
        )
    else:
        ik = VLMIKBaseline(action_chunk=8)
        state = full_plan_poses[0].copy()
        for t in range(0, len(full_plan_poses) - 1, 8):
            p_g = sample_guidance_poses(full_plan_poses, current_step=t, stride=8)
            state = ik.predict_action(state, p_g)[-1]
        err_shifted = float(np.linalg.norm(state[:3] - shifted_goal))
        print(f"VLM+IK executed spliced plan | Final error to shifted goal: {err_shifted*100:.2f} cm")


if __name__ == "__main__":
    main()
