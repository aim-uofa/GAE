#!/usr/bin/env python3
"""Extract Uncolored 512-pt Point Clouds, SE(3) States, Kinetic Keyframes & Actions for LIBERO.

Uses MuJoCo OSMesa exact metric depth unprojection (verified <1 cm alignment with world frame)
parallelized across all 10 tasks in `libero_spatial` (500 demos, ~62k steps).
Saves a compact `.pt` cache for fast GPU training of all Pose-Guided Action policies and
a shared Frozen RGB-D High-Level Keyframe Planner.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")

import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from gae.interface.geometry import crop_and_downsample_pointcloud
from gae.interface.keyframe import extract_keyframes_kinetic
from gae.interface.spline import interpolate_pose_trajectory, normalize_quaternion

LIBERO_WORKSPACE_BOUNDS = ((-0.45, -0.45, 0.85), (0.35, 0.45, 1.45))


def unproject_libero_depth(
    sim,
    depth_raw_hw: np.ndarray,
    K: np.ndarray,
    T_wc: np.ndarray,
    num_points: int = 512,
    stride: int = 2,
    seed: int = 0,
) -> np.ndarray:
    """Unproject LIBERO agentview depth map into an uncolored 512-pt foreground point cloud in world frame."""
    from robosuite.utils.camera_utils import get_real_depth_map

    # Robosuite renders bottom-up; flip vertically to align with top-left pinhole intrinsics K
    d_img = np.clip(depth_raw_hw[::-1, :], 0.0, 0.99999)
    depth = get_real_depth_map(sim, d_img)
    H, W = depth.shape
    vs, us = np.mgrid[0:H:stride, 0:W:stride]
    z = depth[vs, us].reshape(-1).astype(np.float64)
    u = us.reshape(-1).astype(np.float64)
    v = vs.reshape(-1).astype(np.float64)

    valid = np.isfinite(z) & (z > 0.15) & (z < 2.2)
    z, u, v = z[valid], u[valid], v[valid]
    if len(z) == 0:
        return np.zeros((num_points, 3), dtype=np.float32)

    p_cam = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=1)
    p_world = (p_cam @ T_wc[:3, :3].T) + T_wc[:3, 3][None, :]
    return crop_and_downsample_pointcloud(
        p_world.astype(np.float32),
        num_points=num_points,
        workspace_bounds=LIBERO_WORKSPACE_BOUNDS,
        method="uniform",
        seed=seed,
    )


def _extract_single_task(args_tuple: tuple[int, str, str, int, int, int, int]) -> dict:
    task_id, suite_name, dataset_dir, num_keyframes, action_chunk, pcd_stride, max_demos = args_tuple
    os.environ["MUJOCO_GL"] = "osmesa"

    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.camera_utils import (
        get_camera_extrinsic_matrix,
        get_camera_intrinsic_matrix,
        get_real_depth_map,
    )

    t0 = time.time()
    b = benchmark.get_benchmark_dict()[suite_name]()
    task = b.get_task(task_id)
    bddl = os.path.join("/home/tiger/LIBERO/libero/libero/bddl_files", task.problem_folder, task.bddl_file)
    demo_fname = b.get_task_demonstration(task_id).split("/")[-1]
    demo_path = os.path.join(dataset_dir, demo_fname)

    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128, camera_depths=True)
    env.seed(0)
    env.reset()
    sim = env.env.sim
    K = get_camera_intrinsic_matrix(sim, "agentview", 128, 128)
    T_wc = get_camera_extrinsic_matrix(sim, "agentview")

    states_list, guidances_list, gtrajs_list, chunks_list, pcds_list = [], [], [], [], []
    init_rgbs, init_depths, init_tids, init_kfs = [], [], [], []

    with h5py.File(demo_path, "r") as h:
        demo_keys = sorted(h["data"].keys(), key=lambda x: int(x.split("_")[-1]))
        if max_demos > 0:
            demo_keys = demo_keys[:max_demos]

        for d_idx, dk in enumerate(demo_keys):
            grp = h["data"][dk]
            sim_states = grp["states"][:]         # (T, S)
            ee_pos = grp["obs/ee_pos"][:]         # (T, 3)
            ee_ori = grp["obs/ee_ori"][:]         # (T, 3) axis-angle
            grip_st = grp["obs/gripper_states"][:]  # (T, 2)
            actions = grp["actions"][:].astype(np.float32)  # (T, 7)
            T = len(actions)

            # Convert axis-angle -> canonical unit quaternion [qx, qy, qz, qw]
            quats = normalize_quaternion(Rotation.from_rotvec(ee_ori).as_quat())
            # Gripper closed indicator in [0, 1]: action[:, 6] > 0 means closing in LIBERO
            grip_cmd = (actions[:, 6] > 0.0).astype(np.float32)
            grip_obs = np.clip((0.04 - (grip_st[:, 0] - grip_st[:, 1])) / 0.04, 0.0, 1.0).astype(np.float32)
            ee_poses_8d = np.concatenate([ee_pos.astype(np.float32), quats, grip_obs[:, None]], axis=1)

            # Extract sparse kinetic keyframes (GAE Section 3.1) using gripper action transitions
            kf_indices = extract_keyframes_kinetic(ee_poses_8d, grip_cmd, num_waypoints=num_keyframes)
            kf_poses = ee_poses_8d[kf_indices].copy()
            kf_poses[:, 7] = grip_cmd[kf_indices]
            # Fit smooth B-spline guidance trajectory through the sparse keyframes
            vlm_traj = interpolate_pose_trajectory(
                kf_poses[:, :3], kf_poses[:, 3:7], kf_poses[:, 7], num_steps=T, method="bspline", degree=2
            )["poses"]

            # Render initial t=0 RGB-D for the shared Frozen High-Level Keyframe Planner
            env.sim.set_state_from_flattened(sim_states[0])
            env.sim.forward()
            obs0 = env.env._get_observations(force_update=True)
            rgb0 = obs0["agentview_image"][::-1, :, :].copy()  # (128, 128, 3) uint8
            d0 = get_real_depth_map(sim, np.clip(obs0["agentview_depth"][::-1, :, 0], 0.0, 0.99999)).astype(np.float32)
            init_rgbs.append(rgb0)
            init_depths.append(d0)
            init_tids.append(task_id)
            init_kfs.append(kf_poses.astype(np.float32))

            padded_act = np.concatenate([actions, np.repeat(actions[-1:], action_chunk, axis=0)], axis=0)
            padded_vlm = np.concatenate([vlm_traj, np.repeat(vlm_traj[-1:], action_chunk, axis=0)], axis=0)

            # Subsample frames slightly by `pcd_stride` (e.g. 2) -> ~31k crisp 512-pt samples across 500 demos!
            for t in range(0, T - 1, pcd_stride):
                env.sim.set_state_from_flattened(sim_states[t])
                env.sim.forward()
                obs_t = env.env._get_observations(force_update=True)
                pcd_t = unproject_libero_depth(
                    sim, obs_t["agentview_depth"][:, :, 0], K, T_wc, num_points=512, stride=2, seed=task_id * 100000 + d_idx * 1000 + t
                )
                p_g = vlm_traj[min(t + action_chunk, T - 1)]
                g_seg = padded_vlm[t + 1 : t + 1 + action_chunk]
                a_chunk = padded_act[t : t + action_chunk]

                states_list.append(ee_poses_8d[t])
                guidances_list.append(p_g)
                gtrajs_list.append(g_seg)
                chunks_list.append(a_chunk)
                pcds_list.append(pcd_t)

    env.close()
    print(f"  [Task {task_id}] {len(demo_keys)} demos -> {len(states_list)} chunks in {time.time()-t0:.1f}s", flush=True)
    return {
        "states": np.asarray(states_list, dtype=np.float32),
        "guidance_poses": np.asarray(guidances_list, dtype=np.float32),
        "guidance_trajs": np.asarray(gtrajs_list, dtype=np.float32),
        "action_chunks": np.asarray(chunks_list, dtype=np.float32),
        "pointclouds": np.asarray(pcds_list, dtype=np.float32),
        "init_rgbs": np.asarray(init_rgbs, dtype=np.uint8),
        "init_depths": np.asarray(init_depths, dtype=np.float32),
        "init_tids": np.asarray(init_tids, dtype=np.int64),
        "init_kfs": np.asarray(init_kfs, dtype=np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare LIBERO-Spatial 512-pt GAE dataset cache.")
    parser.add_argument("--suite", type=str, default="libero_spatial")
    parser.add_argument("--dataset-dir", type=str, default="/home/tiger/libero_datasets/libero_spatial")
    parser.add_argument("--output-path", type=Path, default=Path("outputs/libero_spatial_cache/libero_spatial_gae.pt"))
    parser.add_argument("--num-keyframes", type=int, default=6)
    parser.add_argument("--action-chunk", type=int, default=8)
    parser.add_argument("--pcd-stride", type=int, default=2)
    parser.add_argument("--max-demos", type=int, default=50)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    t0 = time.time()
    print(f"Extracting {args.suite} across 10 tasks with {args.workers} OSMesa workers...", flush=True)
    jobs = [
        (tid, args.suite, args.dataset_dir, args.num_keyframes, args.action_chunk, args.pcd_stride, args.max_demos)
        for tid in range(10)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_extract_single_task, jobs))

    merged = {}
    for k in results[0].keys():
        arr = np.concatenate([r[k] for r in results], axis=0)
        merged[k] = torch.from_numpy(arr)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, args.output_path)
    print(
        f"Saved LIBERO cache -> {args.output_path} | chunks={len(merged['states']):,} "
        f"| planner_demos={len(merged['init_tids'])} | elapsed={time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
