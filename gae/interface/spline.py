"""B-spline & linear SE(3) trajectory interpolation and guidance pose sampling.

Implements Section 3 & Section 6 (Table 10) of GAE (ICML 2026):
  - Fits a smooth B-spline (default) or piecewise linear curve through sparse 3D
    waypoints and target end-effector orientation predicted by the VLM.
  - Samples guidance poses P_g at regular intervals (default: every 8 steps).
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline
from scipy.spatial.transform import Rotation, Slerp


def normalize_quaternion(quats: np.ndarray) -> np.ndarray:
    """Normalize quaternions [qx, qy, qz, qw] to unit length with canonical hemisphere qw >= 0."""
    q = np.asarray(quats, dtype=np.float64)
    single = q.ndim == 1
    q = q.reshape(-1, 4)
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    q = q / norms
    flip = q[:, 3] < 0.0
    q[flip] *= -1.0
    return (q[0] if single else q).astype(np.float32)


def _chord_length_parameterization(positions: np.ndarray) -> np.ndarray:
    """Monotonic normalized chord-length parameter s in [0, 1] for waypoints."""
    if len(positions) <= 1:
        return np.zeros(len(positions), dtype=np.float64)
    diffs = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    diffs = np.maximum(diffs, 1e-4)  # Ensure strictly increasing knots even for duplicate waypoints
    cum = np.concatenate([[0.0], np.cumsum(diffs)])
    return cum / cum[-1]


def interpolate_pose_trajectory(
    waypoints_pos: np.ndarray,
    waypoints_quat: np.ndarray | None = None,
    waypoints_gripper: np.ndarray | None = None,
    num_steps: int = 40,
    method: str = "bspline",
    degree: int = 3,
) -> dict[str, np.ndarray]:
    """Interpolate sparse 3D waypoints into a dense, smooth SE(3) pose trajectory.

    Args:
        waypoints_pos: (M, 3) sparse 3D positions in base frame.
        waypoints_quat: Optional (M, 4) quaternions [qx, qy, qz, qw]. Defaults to identity.
        waypoints_gripper: Optional (M,) gripper openness/closure targets in [0, 1].
        num_steps: Total number of dense steps along the interpolated trajectory.
        method: "bspline" (default, paper Section 3) or "linear" (Table 10 ablation).
        degree: B-spline degree k (automatically clamped to min(degree, M - 1)).

    Returns:
        dict with:
          - positions: (num_steps, 3) float32
          - velocities: (num_steps, 3) float32 (exact analytic derivative for B-spline)
          - quaternions: (num_steps, 4) float32 [qx, qy, qz, qw]
          - gripper: (num_steps,) float32
          - poses: (num_steps, 8) float32 = [x, y, z, qx, qy, qz, qw, gripper]
    """
    pos = np.asarray(waypoints_pos, dtype=np.float64).reshape(-1, 3)
    m = len(pos)
    if m == 0:
        raise ValueError("waypoints_pos must contain at least one waypoint.")

    if waypoints_quat is None:
        quats = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), (m, 1))
    else:
        quats = normalize_quaternion(np.asarray(waypoints_quat, dtype=np.float64).reshape(-1, 4)).astype(np.float64)

    if waypoints_gripper is None:
        grips = np.zeros(m, dtype=np.float64)
    else:
        grips = np.asarray(waypoints_gripper, dtype=np.float64).reshape(-1)

    if m == 1:
        dense_pos = np.repeat(pos, num_steps, axis=0)
        dense_vel = np.zeros_like(dense_pos)
        dense_quat = np.repeat(quats, num_steps, axis=0)
        dense_grip = np.repeat(grips, num_steps, axis=0)
    else:
        s_knots = _chord_length_parameterization(pos)
        s_eval = np.linspace(0.0, 1.0, num_steps)

        if method == "bspline":
            k = min(degree, m - 1)
            spl: BSpline = make_interp_spline(s_knots, pos, k=k, axis=0)
            dense_pos = spl(s_eval)
            dense_vel = spl.derivative(1)(s_eval)
        elif method == "linear":
            dense_pos = np.stack([np.interp(s_eval, s_knots, pos[:, d]) for d in range(3)], axis=1)
            dense_vel = np.gradient(dense_pos, s_eval, axis=0)
        else:
            raise ValueError(f"Unknown interpolation method '{method}'. Use 'bspline' or 'linear'.")

        # Smooth SLERP over keyframe rotations
        slerp = Slerp(s_knots, Rotation.from_quat(quats))
        dense_quat = normalize_quaternion(slerp(s_eval).as_quat()).astype(np.float64)

        # Nearest-segment step function for discrete gripper open/close transitions
        seg_idx = np.searchsorted(s_knots, s_eval, side="right") - 1
        seg_idx = np.clip(seg_idx, 0, m - 1)
        next_idx = np.clip(seg_idx + 1, 0, m - 1)
        seg_len = np.maximum(s_knots[next_idx] - s_knots[seg_idx], 1e-6)
        alpha = (s_eval - s_knots[seg_idx]) / seg_len
        dense_grip = np.where(alpha >= 0.5, grips[next_idx], grips[seg_idx])

    poses = np.concatenate([dense_pos, dense_quat, dense_grip[:, None]], axis=1).astype(np.float32)
    return {
        "positions": dense_pos.astype(np.float32),
        "velocities": dense_vel.astype(np.float32),
        "quaternions": dense_quat.astype(np.float32),
        "gripper": dense_grip.astype(np.float32),
        "poses": poses,
    }


def sample_guidance_poses(
    dense_poses: np.ndarray,
    current_step: int,
    stride: int = 8,
    num_guidance: int = 1,
) -> np.ndarray:
    """Sample guidance pose(s) P_g at regular intervals along the spline (Section 3: stride=8).

    Args:
        dense_poses: (T, D) interpolated trajectory poses.
        current_step: Current execution timestep t.
        stride: Lookahead interval in steps (paper default: 8, matching action chunk=8).
        num_guidance: Number of lookahead guidance poses to return (default: 1).

    Returns:
        (D,) if num_guidance == 1 else (num_guidance, D) float32 guidance pose(s) P_g.
    """
    T = len(dense_poses)
    indices = [min(current_step + (i + 1) * stride, T - 1) for i in range(num_guidance)]
    sampled = np.asarray(dense_poses[indices], dtype=np.float32)
    return sampled[0] if num_guidance == 1 else sampled
