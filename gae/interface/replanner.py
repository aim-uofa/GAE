"""Closed-Loop Trajectory Update & Online Replanning (Section 3.2, Eqs. 1-2).

When the VLM asynchronously produces updated 3D waypoints P' = {p'_i}_{i=1}^{n'}
while the robot is executing an active trajectory T_0(t), GAE merges the new plan
smoothly at a future merge time t_2:

    k* = argmin_{1 <= i <= n'} ||p'_i - T_0(t_2)||_2                  (Eq. 1)
    gamma = (p'_{k*} - T_0(t_2))^T v_hat_path > 0                     (Eq. 2)

Earlier waypoints are discarded and a C^1 position- and velocity-continuous cubic
Hermite transition spline connects (T_0(t_2), dT_0/dt(t_2)) to the remaining
updated trajectory, enabling smooth online recovery (e.g., re-grasp after slip)
without stopping robot motion.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .spline import interpolate_pose_trajectory, normalize_quaternion


@dataclass
class MergeResult:
    """Result of closed-loop trajectory merging."""

    merged_poses: np.ndarray        # (T_new, 8) [x, y, z, qx, qy, qz, qw, grip]
    merged_positions: np.ndarray    # (T_new, 3)
    merged_velocities: np.ndarray   # (T_new, 3)
    selected_waypoint_idx: int      # k* selected from new waypoints
    directional_score: float        # gamma = (p'_{k*} - T_0(t_2))^T v_hat_path
    triggered_correction: bool      # True if new plan diverged and triggered online merge


class ClosedLoopTrajectoryReplanner:
    """Asynchronous closed-loop trajectory merger with directional consistency (Section 3.2)."""

    def __init__(
        self,
        transition_steps: int = 8,
        remaining_steps_per_segment: int = 8,
        interpolation_method: str = "bspline",
    ):
        self.transition_steps = transition_steps
        self.remaining_steps_per_segment = remaining_steps_per_segment
        self.interpolation_method = interpolation_method

    def select_merge_waypoint(
        self,
        pos_at_merge: np.ndarray,
        path_direction: np.ndarray,
        new_waypoints_pos: np.ndarray,
    ) -> tuple[int, float]:
        """Select merge waypoint k* satisfying Eqs. (1)-(2) (closest + forward directional consistency)."""
        p0 = np.asarray(pos_at_merge, dtype=np.float64).reshape(3)
        v_dir = np.asarray(path_direction, dtype=np.float64).reshape(3)
        v_norm = float(np.linalg.norm(v_dir))
        v_hat = v_dir / v_norm if v_norm > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

        pts = np.asarray(new_waypoints_pos, dtype=np.float64).reshape(-1, 3)
        diffs = pts - p0[None, :]
        dists = np.linalg.norm(diffs, axis=1)
        gammas = diffs @ v_hat  # Eq. (2)

        # Prefer closest waypoint strictly forward along path direction (gamma > 0)
        forward_candidates = np.where(gammas > 0.0)[0]
        if len(forward_candidates) > 0:
            best_local = int(np.argmin(dists[forward_candidates]))
            k_star = int(forward_candidates[best_local])
        else:
            # Fallback if target requires reversal (e.g. re-grasp behind current EE)
            k_star = int(np.argmin(dists))

        return k_star, float(gammas[k_star])

    @staticmethod
    def _cubic_hermite_transition(
        p0: np.ndarray,
        v0: np.ndarray,
        p1: np.ndarray,
        v1: np.ndarray,
        num_steps: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """C^1 position- and velocity-continuous cubic Hermite spline connecting (p0, v0) to (p1, v1)."""
        u = np.linspace(0.0, 1.0, num_steps, dtype=np.float64)[:, None]
        h00 = 2 * u**3 - 3 * u**2 + 1
        h10 = u**3 - 2 * u**2 + u
        h01 = -2 * u**3 + 3 * u**2
        h11 = u**3 - u**2

        dh00 = 6 * u**2 - 6 * u
        dh10 = 3 * u**2 - 4 * u + 1
        dh01 = -6 * u**2 + 6 * u
        dh11 = 3 * u**2 - 2 * u

        pos = h00 * p0 + h10 * v0 + h01 * p1 + h11 * v1
        vel = dh00 * p0 + dh10 * v0 + dh01 * p1 + dh11 * v1
        return pos, vel

    def merge(
        self,
        current_poses: np.ndarray,
        current_velocities: np.ndarray,
        merge_step_idx: int,
        new_waypoints_pos: np.ndarray,
        new_waypoints_quat: np.ndarray | None = None,
        new_waypoints_gripper: np.ndarray | None = None,
        allow_backtrack_replan: bool = True,
    ) -> MergeResult:
        """Merge an asynchronous VLM replan into the active trajectory at `merge_step_idx` (t_2).

        Args:
            current_poses: (T_cur, 8) currently executing SE(3) + gripper trajectory.
            current_velocities: (T_cur, 3) velocities along the active trajectory.
            merge_step_idx: Future merge index t_2 along `current_poses`.
            new_waypoints_pos: (n', 3) updated 3D waypoints P' from VLM.
            new_waypoints_quat: Optional (n', 4) updated quaternions.
            new_waypoints_gripper: Optional (n',) updated gripper targets.
            allow_backtrack_replan: If True and all new waypoints lie behind EE (e.g., object slip
                                    requiring re-grasp), start from waypoint 0 cleanly.

        Returns:
            MergeResult containing the smooth spliced trajectory from t_2 onward.
        """
        t2 = int(np.clip(merge_step_idx, 0, len(current_poses) - 1))
        pose_t2 = np.asarray(current_poses[t2], dtype=np.float64)
        p_t2 = pose_t2[:3]
        q_t2 = normalize_quaternion(pose_t2[3:7]).astype(np.float64)
        g_t2 = float(pose_t2[7])
        v_t2 = np.asarray(current_velocities[t2], dtype=np.float64)

        pts_new = np.asarray(new_waypoints_pos, dtype=np.float64).reshape(-1, 3)
        n_new = len(pts_new)
        if new_waypoints_quat is None:
            quats_new = np.tile(q_t2, (n_new, 1))
        else:
            quats_new = normalize_quaternion(np.asarray(new_waypoints_quat, dtype=np.float64).reshape(-1, 4)).astype(np.float64)
        if new_waypoints_gripper is None:
            grips_new = np.full(n_new, g_t2, dtype=np.float64)
        else:
            grips_new = np.asarray(new_waypoints_gripper, dtype=np.float64).reshape(-1)

        k_star, gamma = self.select_merge_waypoint(p_t2, v_t2, pts_new)
        if gamma <= 0.0 and allow_backtrack_replan:
            # Explicit recovery case (e.g., object slipped behind EE -> start corrective re-grasp from wp 0)
            k_star = 0

        rem_pos = pts_new[k_star:]
        rem_quat = quats_new[k_star:]
        rem_grip = grips_new[k_star:]

        # Interpolate remaining updated trajectory
        rem_steps = max(self.remaining_steps_per_segment * max(len(rem_pos) - 1, 1), self.remaining_steps_per_segment)
        rem_traj = interpolate_pose_trajectory(
            rem_pos, rem_quat, rem_grip, num_steps=rem_steps, method=self.interpolation_method
        )

        # Build C^1 transition spline from (T_0(t_2), dT_0/dt(t_2)) to start of remaining trajectory
        p_target = rem_traj["positions"][0].astype(np.float64)
        v_target = rem_traj["velocities"][0].astype(np.float64)
        # Scale endpoint tangents proportionally to chord length for well-behaved transition curvature
        chord = float(np.linalg.norm(p_target - p_t2))
        v0_scaled = v_t2 / max(float(np.linalg.norm(v_t2)), 1e-6) * min(chord, float(np.linalg.norm(v_t2)))
        v1_scaled = v_target / max(float(np.linalg.norm(v_target)), 1e-6) * min(chord, float(np.linalg.norm(v_target)))

        trans_pos, trans_vel = self._cubic_hermite_transition(
            p_t2, v0_scaled, p_target, v1_scaled, num_steps=self.transition_steps
        )
        slerp_t = Slerp([0.0, 1.0], Rotation.from_quat(np.stack([q_t2, rem_traj["quaternions"][0]])))
        trans_quat = normalize_quaternion(slerp_t(np.linspace(0.0, 1.0, self.transition_steps)).as_quat()).astype(np.float64)
        trans_grip = np.where(
            np.linspace(0.0, 1.0, self.transition_steps) < 0.5, g_t2, float(rem_traj["gripper"][0])
        )
        trans_poses = np.concatenate([trans_pos, trans_quat, trans_grip[:, None]], axis=1)

        # Splice transition (dropping duplicate join frame) + remaining trajectory
        merged_poses = np.concatenate([trans_poses[:-1], rem_traj["poses"]], axis=0).astype(np.float32)
        merged_pos = np.concatenate([trans_pos[:-1], rem_traj["positions"]], axis=0).astype(np.float32)
        merged_vel = np.concatenate([trans_vel[:-1], rem_traj["velocities"]], axis=0).astype(np.float32)

        return MergeResult(
            merged_poses=merged_poses,
            merged_positions=merged_pos,
            merged_velocities=merged_vel,
            selected_waypoint_idx=k_star,
            directional_score=gamma,
            triggered_correction=True,
        )
