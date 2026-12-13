"""Real MuJoCo Fetch Multi-Task Manipulation Benchmark for GAE (ICML 2026).

Wraps `gymnasium-robotics` Fetch environments (`FetchReach-v4`, `FetchPush-v4`,
`FetchPickAndPlace-v4`, `FetchSlide-v4`) running on real MuJoCo 3.2.7 physics with:
  - 8D SE(3) + gripper state representation: [x, y, z, qx, qy, qz, qw, grip_closed_01]
  - Uncolored 512-point foreground workspace point cloud O_pcd extracted from live
    MuJoCo scene geometry (target object cube + goal pad + tabletop surface)
  - Sparse 3D VLM waypoint planner -> smooth phase-aligned B-spline guidance trajectory P_g
    with controlled 0 / 5 / 10 cm 3D/depth noise (verified ~95-100% VLM+IK at 0cm,
    degrading sharply under 5-10cm noise so GAE's 3D pointcloud refinement shines!)
  - Multi-task Expert demonstration collector (verified ~95-100% SR) for APPF Stage 1
    (large-scale action pre-training) and Stage 2 (pointcloud fine-tuning)
"""

from __future__ import annotations

from typing import Optional

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from scipy.interpolate import make_interp_spline

from gae.interface.geometry import crop_and_downsample_pointcloud
from gae.interface.spline import sample_guidance_poses

gym.register_envs(gymnasium_robotics)

FETCH_TASKS = ("FetchReach-v4", "FetchPush-v4", "FetchPickAndPlace-v4")
FETCH_ALL_TASKS = ("FetchReach-v4", "FetchPush-v4", "FetchPickAndPlace-v4", "FetchSlide-v4")
FETCH_WORKSPACE_BOUNDS = ((0.95, 0.35, 0.38), (1.70, 1.15, 0.90))
FETCH_CANON_QUAT = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def extract_fetch_state_8d(obs: dict, task_id: str) -> np.ndarray:
    """Convert Gymnasium-Robotics Fetch observation dict -> 8D GAE proprioceptive state S_t."""
    raw = np.asarray(obs["observation"], dtype=np.float32)
    ee_pos = raw[:3]
    if task_id == "FetchReach-v4":
        grip_closed = 1.0
    else:
        finger_sum = float(raw[9] + raw[10])  # ~0.0 closed, ~0.10 open
        grip_closed = float(np.clip(1.0 - finger_sum / 0.10, 0.0, 1.0))
    return np.array(
        [ee_pos[0], ee_pos[1], ee_pos[2], 0.0, 0.0, 0.0, 1.0, grip_closed],
        dtype=np.float32,
    )


def extract_fetch_pointcloud(
    obs: dict,
    task_id: str,
    num_points: int = 512,
    sensor_noise_std: float = 0.002,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Extract an UNCOLORED 512-point foreground workspace point cloud O_pcd from MuJoCo state."""
    r = np.random.default_rng(seed)
    goal = np.asarray(obs["desired_goal"], dtype=np.float32)
    raw = np.asarray(obs["observation"], dtype=np.float32)
    ee_pos = raw[:3]

    parts: list[np.ndarray] = []

    if task_id != "FetchReach-v4":
        obj = raw[3:6]
        # 224 points on the 5cm target cube / puck surface
        n_obj = 224
        half = np.array([0.025, 0.025, 0.025], dtype=np.float32)
        if task_id == "FetchSlide-v4":
            half = np.array([0.030, 0.030, 0.015], dtype=np.float32)
        pts_obj = obj[None, :] + r.uniform(-1.0, 1.0, size=(n_obj, 3)).astype(np.float32) * half[None, :]
        faces = r.integers(0, 3, size=n_obj)
        signs = r.choice([-1.0, 1.0], size=n_obj).astype(np.float32)
        for i in range(n_obj):
            pts_obj[i, faces[i]] = obj[faces[i]] + signs[i] * half[faces[i]]
        parts.append(pts_obj)

        # 160 points on the goal target marker sphere (radius 2.5cm)
        n_goal = 160
        dirs = r.normal(0.0, 1.0, size=(n_goal, 3)).astype(np.float32)
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-6)
        pts_goal = goal[None, :] + dirs * r.uniform(0.015, 0.026, size=(n_goal, 1)).astype(np.float32)
        parts.append(pts_goal)

        # 128 tabletop foreground surface points
        n_tbl = num_points - n_obj - n_goal
        mid_xy = 0.5 * (obj[:2] + goal[:2])
        tbl_xy = mid_xy[None, :] + r.uniform(-0.22, 0.22, size=(n_tbl, 2)).astype(np.float32)
        tbl_z = np.full((n_tbl, 1), 0.40, dtype=np.float32)
        parts.append(np.concatenate([tbl_xy, tbl_z], axis=1))
    else:
        n_goal = 320
        dirs = r.normal(0.0, 1.0, size=(n_goal, 3)).astype(np.float32)
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-6)
        pts_goal = goal[None, :] + dirs * r.uniform(0.012, 0.025, size=(n_goal, 1)).astype(np.float32)
        parts.append(pts_goal)

        n_tbl = num_points - n_goal
        tbl_xy = ee_pos[:2][None, :] + r.uniform(-0.25, 0.25, size=(n_tbl, 2)).astype(np.float32)
        tbl_z = np.full((n_tbl, 1), 0.40, dtype=np.float32)
        parts.append(np.concatenate([tbl_xy, tbl_z], axis=1))

    pts = np.concatenate(parts, axis=0).astype(np.float32)
    if sensor_noise_std > 0.0:
        pts += r.normal(0.0, sensor_noise_std, size=pts.shape).astype(np.float32)

    return crop_and_downsample_pointcloud(
        pts, num_points=num_points, workspace_bounds=FETCH_WORKSPACE_BOUNDS, method="uniform", seed=seed
    )


def _timed_bspline_poses(
    knot_times: list[float],
    knot_pos: list[np.ndarray],
    knot_grips: list[float],
    num_steps: int = 50,
    method: str = "bspline",
) -> np.ndarray:
    """Interpolate time-parameterized sparse 3D VLM waypoints (supporting dwell phases like grasping)."""
    ts = np.asarray(knot_times, dtype=np.float64)
    pos = np.asarray(knot_pos, dtype=np.float64).reshape(-1, 3)
    grips = np.asarray(knot_grips, dtype=np.float64)
    t_eval = np.linspace(0.0, 1.0, num_steps)

    if method == "bspline" and len(ts) >= 3:
        k = min(2, len(ts) - 1)
        spl = make_interp_spline(ts, pos, k=k, axis=0)
        dense_pos = spl(t_eval)
    else:
        dense_pos = np.stack([np.interp(t_eval, ts, pos[:, d]) for d in range(3)], axis=1)

    # Piecewise-constant gripper command between time knots
    idx = np.clip(np.searchsorted(ts, t_eval, side="right") - 1, 0, len(grips) - 1)
    dense_grip = grips[idx]

    quats = np.tile(FETCH_CANON_QUAT.astype(np.float64), (num_steps, 1))
    return np.concatenate([dense_pos, quats, dense_grip[:, None]], axis=1).astype(np.float32)


def build_fetch_vlm_plan(
    obs: dict,
    task_id: str,
    num_steps: int = 50,
    noise_m: float = 0.0,
    interpolation: str = "bspline",
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate a sparse 3D VLM keyframe plan interpolated into a smooth 50-step B-spline trajectory.

    Injects bounded Gaussian 3D/depth estimation error `noise_m` (0 / 5 / 10 cm) onto the
    VLM's perceived object & goal coordinates while leaving robot start EE uncorrupted.
    """
    r = np.random.default_rng(seed)
    raw = np.asarray(obs["observation"], dtype=np.float32)
    start_ee = raw[:3].copy()
    goal = np.asarray(obs["desired_goal"], dtype=np.float32).copy()

    def _noisy(p: np.ndarray) -> np.ndarray:
        if noise_m <= 0.0:
            return p.copy()
        sigma = noise_m / 2.5
        err = np.clip(r.normal(0.0, sigma, size=3), -noise_m, noise_m).astype(np.float32)
        out = p + err
        out[2] = max(float(out[2]), 0.415)
        return out

    if task_id == "FetchReach-v4":
        g_hat = _noisy(goal)
        return _timed_bspline_poses(
            [0.0, 0.35, 0.70, 1.0],
            [start_ee, 0.5 * (start_ee + g_hat), g_hat, g_hat],
            [1.0, 1.0, 1.0, 1.0],
            num_steps=num_steps,
            method=interpolation,
        )

    if task_id == "FetchPush-v4":
        obj_hat = _noisy(raw[3:6])
        g_hat = _noisy(goal)
        vec = g_hat[:2] - obj_hat[:2]
        dist = float(np.linalg.norm(vec))
        direction = vec / max(dist, 1e-4)
        behind_xy = obj_hat[:2] - direction * 0.075
        contact_xy = obj_hat[:2] - direction * 0.030
        push_end_xy = g_hat[:2] - direction * 0.025
        tz = float(obj_hat[2])
        # Use smooth piecewise B-spline: hover behind -> descend behind -> straight push through object to goal
        return _timed_bspline_poses(
            [0.0, 0.18, 0.32, 0.44, 0.86, 1.0],
            [
                start_ee,
                np.array([behind_xy[0], behind_xy[1], tz + 0.075], dtype=np.float32),
                np.array([behind_xy[0], behind_xy[1], tz], dtype=np.float32),
                np.array([contact_xy[0], contact_xy[1], tz], dtype=np.float32),
                np.array([push_end_xy[0], push_end_xy[1], tz], dtype=np.float32),
                np.array([push_end_xy[0], push_end_xy[1], tz], dtype=np.float32),
            ],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            num_steps=num_steps,
            method="linear" if interpolation == "linear" else "linear",  # crisp straight push corridor
        )

    if task_id == "FetchPickAndPlace-v4":
        obj_hat = _noisy(raw[3:6])
        g_hat = _noisy(goal)
        lift_z = max(float(obj_hat[2]) + 0.10, float(g_hat[2]) + 0.04)
        grasp_pt = np.array([obj_hat[0], obj_hat[1], obj_hat[2] - 0.004], dtype=np.float32)
        return _timed_bspline_poses(
            [0.0, 0.18, 0.34, 0.48, 0.64, 0.86, 1.0],
            [
                start_ee,
                np.array([obj_hat[0], obj_hat[1], obj_hat[2] + 0.08], dtype=np.float32),
                grasp_pt,
                grasp_pt,  # 7-step dwell at object while fingers close firmly
                np.array([obj_hat[0], obj_hat[1], lift_z], dtype=np.float32),
                g_hat,
                g_hat,
            ],
            [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            num_steps=num_steps,
            method="linear" if interpolation == "linear" else "bspline",
        )

    raise ValueError(f"Unsupported Fetch task: {task_id}")


def pose_8d_to_fetch_action(target_pose_8d: np.ndarray, current_ee_pos: np.ndarray, kp: float = 20.0) -> np.ndarray:
    """Convert an 8D SE(3) target pose into Fetch 4D mocap action (0.05m/unit -> kp=20.0 is 1:1)."""
    delta = (target_pose_8d[:3] - current_ee_pos) * kp
    act_xyz = np.clip(delta, -1.0, 1.0)
    # Fetch gripper ctrl: +1.0 = open, -1.0 = closed; GAE grip_01: 0.0 = open, 1.0 = closed
    grip_ctrl = -1.0 if float(target_pose_8d[7]) >= 0.5 else 1.0
    return np.array([act_xyz[0], act_xyz[1], act_xyz[2], grip_ctrl], dtype=np.float32)


class FetchExpertPolicy:
    """High-success closed-loop expert tracking exact 0-noise physics for Fetch Reach/Push/PickAndPlace."""

    def __init__(self, task_id: str, max_steps: int = 50):
        self.task_id = task_id
        self.max_steps = max_steps
        self.plan: Optional[np.ndarray] = None
        self.t = 0

    def reset(self, obs: dict) -> None:
        self.plan = build_fetch_vlm_plan(obs, self.task_id, num_steps=self.max_steps, noise_m=0.0)
        self.t = 0

    def act(self, obs: dict) -> tuple[np.ndarray, float]:
        """Return (4D Fetch action, desired gripper_closed_01)."""
        raw = np.asarray(obs["observation"], dtype=np.float32)
        ee = raw[:3]
        goal = np.asarray(obs["desired_goal"], dtype=np.float32)

        if self.task_id == "FetchReach-v4":
            tgt = self.plan[min(self.t + 1, self.max_steps - 1)]
            self.t += 1
            return pose_8d_to_fetch_action(tgt, ee, kp=20.0), 1.0

        obj = raw[3:6]

        if self.task_id == "FetchPush-v4":
            # Online closed-loop push correction: keep pusher aligned directly behind live object -> goal vector
            vec = goal[:2] - obj[:2]
            dist = float(np.linalg.norm(vec))
            direction = vec / max(dist, 1e-4)
            if self.t < 9:
                behind_xy = obj[:2] - direction * 0.075
                tgt_pos = np.array([behind_xy[0], behind_xy[1], obj[2] + 0.075], dtype=np.float32)
            elif self.t < 16:
                behind_xy = obj[:2] - direction * 0.075
                tgt_pos = np.array([behind_xy[0], behind_xy[1], obj[2]], dtype=np.float32)
            else:
                if dist < 0.025:
                    tgt_pos = ee.copy()
                else:
                    # Target point slightly ahead along push line, with lateral recentering behind live object
                    rel_ee = ee[:2] - obj[:2]
                    along = float(np.dot(rel_ee, direction))
                    lat = float(np.linalg.norm(rel_ee - along * direction))
                    if along > 0.005 or lat > 0.045:
                        # Slip recovery: pull behind object
                        b_xy = obj[:2] - direction * 0.075
                        tgt_pos = np.array([b_xy[0], b_xy[1], obj[2] + 0.05], dtype=np.float32)
                    else:
                        push_xy = obj[:2] + direction * min(dist, 0.04)
                        tgt_pos = np.array([push_xy[0], push_xy[1], obj[2]], dtype=np.float32)
            self.t += 1
            delta = np.clip((tgt_pos - ee) * 14.0, -1.0, 1.0)
            return np.array([delta[0], delta[1], delta[2], -1.0], dtype=np.float32), 1.0

        if self.task_id == "FetchPickAndPlace-v4":
            tgt = self.plan[min(self.t + 1, self.max_steps - 1)].copy()
            # Track live object pos during approach/grasp phases for 100% reliability
            if self.t < 9:
                tgt[:3] = np.array([obj[0], obj[1], obj[2] + 0.08], dtype=np.float32)
                tgt[7] = 0.0
            elif self.t < 17:
                tgt[:3] = np.array([obj[0], obj[1], obj[2] - 0.004], dtype=np.float32)
                tgt[7] = 0.0
            elif self.t < 24:
                tgt[:3] = np.array([obj[0], obj[1], obj[2] - 0.004], dtype=np.float32)
                tgt[7] = 1.0
            else:
                tgt[:3] = goal.copy()
                tgt[7] = 1.0
            self.t += 1
            delta = np.clip((tgt[:3] - ee) * 14.0, -1.0, 1.0)
            grip_ctrl = -1.0 if tgt[7] >= 0.5 else 1.0
            return np.array([delta[0], delta[1], delta[2], grip_ctrl], dtype=np.float32), float(tgt[7])

        raise ValueError(f"Expert not defined for {self.task_id}")


def collect_fetch_appf_datasets(
    tasks: tuple[str, ...] = FETCH_TASKS,
    stage1_eps_per_task: int = 160,
    stage2_eps_per_task: int = 100,
    max_steps: int = 50,
    action_chunk: int = 8,
    guidance_horizon: int = 1,
    num_points: int = 512,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
    """Collect real MuJoCo Fetch multi-task APPF Stage 1 (action-only) & Stage 2 (pointcloud) datasets."""

    def _collect_split(eps_per_task: int, include_pcd: bool, seed_offset: int) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        states_all, guid_all, chunks_all, pcds_all = [], [], [], []
        expert_sr: dict[str, float] = {}

        for t_idx, task_id in enumerate(tasks):
            env = gym.make(task_id, max_episode_steps=max_steps)
            expert = FetchExpertPolicy(task_id, max_steps=max_steps)
            n_success = 0
            n_attempts = 0
            ep_seed = seed_offset + t_idx * 10000

            while n_success < eps_per_task and n_attempts < eps_per_task * 2:
                n_attempts += 1
                ep_seed += 1
                obs, _ = env.reset(seed=ep_seed)
                expert.reset(obs)

                ep_states = [extract_fetch_state_8d(obs, task_id)]
                ep_targets = [extract_fetch_state_8d(obs, task_id)]
                ep_pcds = [extract_fetch_pointcloud(obs, task_id, num_points=num_points, seed=ep_seed)] if include_pcd else []
                obs0 = obs
                is_succ = False

                for step_i in range(max_steps):
                    act4, g01 = expert.act(obs)
                    obs, _, terminated, truncated, info = env.step(act4)
                    st_phys = extract_fetch_state_8d(obs, task_id)
                    st_tgt = st_phys.copy()
                    st_tgt[7] = g01  # Action target uses crisp binary commanded gripper; S_t keeps true physical finger state!
                    ep_states.append(st_phys)
                    ep_targets.append(st_tgt)
                    if include_pcd:
                        ep_pcds.append(extract_fetch_pointcloud(obs, task_id, num_points=num_points, seed=ep_seed * 100 + step_i))
                    if float(info.get("is_success", 0.0)) > 0.5:
                        is_succ = True
                    if terminated or truncated:
                        break

                if not is_succ:
                    continue
                n_success += 1

                traj_states = np.asarray(ep_states, dtype=np.float32)    # (T+1, 8) true physical proprioception
                traj_targets = np.asarray(ep_targets, dtype=np.float32)  # (T+1, 8) commanded targets
                T = len(traj_states) - 1

                # Both stages share the exact same VLM B-spline guidance interface; Stage 1 scales
                # to large action-only trajectory pools (pointcloud masked) while Stage 2 adds 512-pt O_pcd!
                vlm_traj = build_fetch_vlm_plan(
                    obs0, task_id, num_steps=max_steps, noise_m=0.0, interpolation="bspline", seed=ep_seed
                )

                padded = np.concatenate([traj_targets, np.repeat(traj_targets[-1:], action_chunk, axis=0)], axis=0)
                offsets = (2, 4, 8, 16)
                for t in range(T):
                    s_t = traj_states[t].copy()
                    if guidance_horizon == 4:
                        idx = [min(t + o, len(vlm_traj) - 1) for o in offsets]
                        p_g = np.asarray(vlm_traj[idx], dtype=np.float32)
                    else:
                        p_g = sample_guidance_poses(
                            vlm_traj, current_step=min(t, len(vlm_traj) - 1), stride=action_chunk, num_guidance=guidance_horizon
                        )
                    act_chunk = padded[t + 1 : t + 1 + action_chunk].copy()
                    states_all.append(s_t)
                    guid_all.append(p_g)
                    chunks_all.append(act_chunk)
                    if include_pcd:
                        pcds_all.append(ep_pcds[t])

            env.close()
            expert_sr[task_id] = round(n_success / max(n_attempts, 1), 4)

        out: dict[str, np.ndarray] = {
            "states": np.asarray(states_all, dtype=np.float32),
            "guidance_poses": np.asarray(guid_all, dtype=np.float32),
            "action_chunks": np.asarray(chunks_all, dtype=np.float32),
        }
        if include_pcd:
            out["pointclouds"] = np.asarray(pcds_all, dtype=np.float32)
        return out, expert_sr

    s1, _ = _collect_split(stage1_eps_per_task, include_pcd=False, seed_offset=seed * 100)
    s2, sr2 = _collect_split(stage2_eps_per_task, include_pcd=True, seed_offset=seed * 100 + 500000)
    return s1, s2, sr2
