"""Camera/base geometry transforms and uncolored 512-point point cloud preprocessing.

Implements Section 3 & Appendix A of GAE (ICML 2026):
  - Camera-frame (u, v, d) <-> robot base-frame 3D SE(3) transforms.
  - Foreground workspace cropping and uniform downsampling to 512 uncolored points.
  - Controlled depth estimation noise injection (Section 6 / Table 7 ablation).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.spatial.transform import Rotation


def _as_extrinsics(extrinsics: Optional[np.ndarray | Sequence[Sequence[float]]]) -> np.ndarray:
    """Return a 4x4 camera-to-base homogeneous transform matrix (identity if None)."""
    if extrinsics is None:
        return np.eye(4, dtype=np.float64)
    T = np.asarray(extrinsics, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"Expected 4x4 camera-to-base extrinsics matrix, got {T.shape}")
    return T


def unproject_uvd_to_base(
    waypoints_uvd: np.ndarray | Sequence[Sequence[float]],
    intrinsics: np.ndarray | Sequence[Sequence[float]],
    img_w: int,
    img_h: int,
    cam_to_base: Optional[np.ndarray | Sequence[Sequence[float]]] = None,
    uvd_norm: Optional[float] = 1000.0,
) -> np.ndarray:
    """Unproject camera-frame waypoints [u, v, depth_m] to robot base-frame XYZ (m).

    Args:
        waypoints_uvd: (N, 3) array of [u, v, depth_m].
        intrinsics: 3x3 pinhole intrinsic matrix K.
        img_w: Image width in pixels corresponding to K.
        img_h: Image height in pixels corresponding to K.
        cam_to_base: Optional 4x4 transform mapping camera frame -> robot base frame.
        uvd_norm: Normalization range of (u, v) (1000.0 for Qwen-VL normalized coords,
                  1.0 for [0, 1], or None if already in pixels).

    Returns:
        (N, 3) float32 array of 3D positions in robot base frame.
    """
    coords = np.asarray(waypoints_uvd, dtype=np.float64)
    if coords.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    coords = coords.reshape(-1, 3)

    K_inv = np.linalg.inv(np.asarray(intrinsics, dtype=np.float64))
    if uvd_norm is None:
        u_px, v_px = coords[:, 0], coords[:, 1]
    else:
        u_px = (coords[:, 0] / float(uvd_norm)) * float(img_w)
        v_px = (coords[:, 1] / float(uvd_norm)) * float(img_h)

    depth = coords[:, 2:3]
    hom_px = np.stack([u_px, v_px, np.ones_like(u_px)], axis=1)
    p_cam = depth * (hom_px @ K_inv.T)

    T = _as_extrinsics(cam_to_base)
    p_base = (p_cam @ T[:3, :3].T) + T[:3, 3][None, :]
    return p_base.astype(np.float32)


def project_base_to_uvd(
    pts_base: np.ndarray | Sequence[Sequence[float]],
    intrinsics: np.ndarray | Sequence[Sequence[float]],
    img_w: int,
    img_h: int,
    cam_to_base: Optional[np.ndarray | Sequence[Sequence[float]]] = None,
    uvd_norm: Optional[float] = 1000.0,
) -> np.ndarray:
    """Project base-frame 3D positions (N, 3) into camera-frame [u, v, depth_m]."""
    pts = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    K = np.asarray(intrinsics, dtype=np.float64)
    T_inv = np.linalg.inv(_as_extrinsics(cam_to_base))
    p_cam = (pts @ T_inv[:3, :3].T) + T_inv[:3, 3][None, :]
    z = np.clip(p_cam[:, 2], 1e-4, None)
    u_px = K[0, 0] * (p_cam[:, 0] / z) + K[0, 2]
    v_px = K[1, 1] * (p_cam[:, 1] / z) + K[1, 2]

    if uvd_norm is not None:
        u_px = (u_px / float(img_w)) * float(uvd_norm)
        v_px = (v_px / float(img_h)) * float(uvd_norm)
    return np.stack([u_px, v_px, z], axis=1).astype(np.float32)


def transform_poses_camera_to_base(
    poses_cam: np.ndarray,
    cam_to_base: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Transform SE(3) poses (N, 7) = [x, y, z, qx, qy, qz, qw] from camera frame to base frame."""
    poses = np.asarray(poses_cam, dtype=np.float64).reshape(-1, 7)
    T = _as_extrinsics(cam_to_base)
    R_cb = T[:3, :3]
    t_cb = T[:3, 3]

    pos_base = (poses[:, :3] @ R_cb.T) + t_cb[None, :]
    rot_cb = Rotation.from_matrix(R_cb)
    rot_cam = Rotation.from_quat(poses[:, 3:7])
    quat_base = (rot_cb * rot_cam).as_quat()
    # Keep canonical hemisphere qw >= 0 for smooth learning & interpolation
    flip = quat_base[:, 3] < 0
    quat_base[flip] *= -1.0

    return np.concatenate([pos_base, quat_base], axis=1).astype(np.float32)


def inject_depth_noise(
    depth: np.ndarray,
    max_noise_m: float,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Inject bounded Gaussian depth noise (Section 6, Table 7: sigma_max in {0, 1, 10, 50} cm)."""
    if max_noise_m <= 0.0:
        return depth.astype(np.float32, copy=True)
    rng = np.random.default_rng(seed)
    # 3-sigma bounded Gaussian noise with amplitude max_noise_m
    sigma = max_noise_m / 3.0
    noise = np.clip(rng.normal(0.0, sigma, size=depth.shape), -max_noise_m, max_noise_m)
    noisy = depth.astype(np.float32) + noise.astype(np.float32)
    return np.clip(noisy, 0.05, 10.0)


def unproject_depth_to_uncolored_pointcloud(
    depth: np.ndarray,
    intrinsics: np.ndarray | Sequence[Sequence[float]],
    cam_to_base: Optional[np.ndarray | Sequence[Sequence[float]]] = None,
    foreground_mask: Optional[np.ndarray] = None,
    depth_min: float = 0.05,
    depth_max: float = 3.0,
    stride: int = 2,
) -> np.ndarray:
    """Unproject a depth map into an UNCOLORED 3D point cloud (N, 3) in robot base frame.

    GAE uses exclusively uncolored point clouds (Section 3.3 & Appendix A) so the
    Action Expert focuses purely on 3D geometric structure rather than visual texture.
    """
    H, W = depth.shape[:2]
    K = np.asarray(intrinsics, dtype=np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    vs, us = np.mgrid[0:H:stride, 0:W:stride]
    z = depth[vs, us].astype(np.float64)
    valid = np.isfinite(z) & (z >= depth_min) & (z <= depth_max)
    if foreground_mask is not None:
        valid &= foreground_mask[vs, us].astype(bool)

    z = z[valid]
    us = us[valid].astype(np.float64)
    vs = vs[valid].astype(np.float64)
    if z.size == 0:
        return np.zeros((0, 3), dtype=np.float32)

    p_cam = np.stack([(us - cx) * z / fx, (vs - cy) * z / fy, z], axis=1)
    T = _as_extrinsics(cam_to_base)
    p_base = (p_cam @ T[:3, :3].T) + T[:3, 3][None, :]
    return p_base.astype(np.float32)


def _fps_indices(xyz: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = len(xyz)
    if k >= n:
        return np.arange(n, dtype=np.int64)
    sel = np.empty(k, dtype=np.int64)
    dists = np.full(n, np.inf, dtype=np.float64)
    cur = int(rng.integers(0, n))
    pts = xyz.astype(np.float64)
    for i in range(k):
        sel[i] = cur
        diff = pts - pts[cur]
        d2 = np.einsum("ij,ij->i", diff, diff)
        dists = np.minimum(dists, d2)
        cur = int(np.argmax(dists))
    return sel


def crop_and_downsample_pointcloud(
    points: np.ndarray,
    num_points: int = 512,
    workspace_bounds: Optional[tuple[Sequence[float], Sequence[float]]] = None,
    method: str = "uniform",
    seed: Optional[int] = None,
) -> np.ndarray:
    """Foreground-crop and downsample an uncolored point cloud to 512 points (Appendix A).

    Args:
        points: (N, 3) XYZ coordinates in robot base frame.
        num_points: Target number of points (paper default: 512).
        workspace_bounds: Optional ((x_min, y_min, z_min), (x_max, y_max, z_max)) crop box.
        method: "uniform" (random uniform downsampling, Appendix A default) or "fps".
        seed: Optional random seed.

    Returns:
        (num_points, 3) float32 uncolored point cloud O_pcd.
    """
    rng = np.random.default_rng(seed)
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)

    if workspace_bounds is not None and len(pts) > 0:
        lo = np.asarray(workspace_bounds[0], dtype=np.float32)
        hi = np.asarray(workspace_bounds[1], dtype=np.float32)
        mask = np.all((pts >= lo[None, :]) & (pts <= hi[None, :]), axis=1)
        if mask.any():
            pts = pts[mask]

    n = len(pts)
    if n == 0:
        return np.zeros((num_points, 3), dtype=np.float32)
    if n == num_points:
        return pts
    if n < num_points:
        pad = rng.integers(0, n, size=num_points - n)
        return np.concatenate([pts, pts[pad]], axis=0).astype(np.float32)

    if method == "uniform":
        idx = rng.choice(n, size=num_points, replace=False)
    elif method == "fps":
        idx = _fps_indices(pts, num_points, rng)
    else:
        raise ValueError(f"Unknown downsampling method '{method}'. Use 'uniform' or 'fps'.")
    return pts[idx].astype(np.float32)
