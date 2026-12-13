"""Action Smoothness & Jerk Suppression Metrics (Acceptance Criterion: >=75% Suppression).

Provides rigorous, reproducible kinematic jitter / jerk metrics comparing
unsmoothed execution (linear guidance / raw open-loop action chunks without
temporal ensembling) against smoothed GAE execution (B-Spline / PCHIP guidance
+ receding-horizon Temporal Action Ensembling):

  - 3rd-order translational Jerk RMS:  sqrt(mean(||d^3 p / dt^3||^2)) [m/s^3]
  - 2nd-order translational Accel RMS: sqrt(mean(||d^2 p / dt^2||^2)) [m/s^2]
  - Peak Jerk:                         max(||d^3 p / dt^3||)         [m/s^3]
  - Angular Jerk RMS (from quats):     sqrt(mean(||d^2 omega / dt^2||^2)) [rad/s^3]
  - Action-Delta Total Variation (TV): mean(||delta_a[t] - delta_a[t-1]||)
  - High-Frequency Spectral Energy Ratio (above Nyquist/2)
  - Suppression Rate:                  (raw - smooth) / raw * 100%
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.spatial.transform import Rotation


def _extract_arm_xyz_slices(dim: int) -> list[slice]:
    if dim == 3:
        return [slice(0, 3)]
    if dim == 8:
        return [slice(0, 3)]
    if dim >= 16:
        return [slice(0, 3), slice(8, 11)]
    return [slice(0, min(dim, 3))]


def _extract_arm_quat_slices(dim: int) -> list[slice]:
    if dim == 8:
        return [slice(3, 7)]
    if dim >= 16:
        return [slice(3, 7), slice(11, 15)]
    return []


def compute_trajectory_jerk_metrics(
    trajectory: np.ndarray,
    dt: float = 0.05,
) -> dict[str, float]:
    """Compute kinematic smoothness & jitter metrics for a single-arm or dual-arm trajectory.

    Args:
        trajectory: (T, D) pose trajectory (D=3 xyz, D=8 SE(3)+grip, or D>=16 dual-arm SE(3)).
        dt: Control period in seconds (default 0.05s = 20 Hz).
    """
    traj = np.asarray(trajectory, dtype=np.float64)
    if traj.ndim != 2 or len(traj) < 4:
        raise ValueError(f"Trajectory must have shape (T>=4, D), got {traj.shape}")

    D = traj.shape[1]
    xyz_slices = _extract_arm_xyz_slices(D)
    quat_slices = _extract_arm_quat_slices(D)

    vel_norms, acc_norms, jerk_norms, tv_vals, hf_ratios = [], [], [], [], []
    for sl in xyz_slices:
        p = traj[:, sl]
        v = np.diff(p, axis=0) / dt
        a = np.diff(v, axis=0) / dt
        j = np.diff(a, axis=0) / dt

        vel_norms.append(np.linalg.norm(v, axis=-1))
        acc_norms.append(np.linalg.norm(a, axis=-1))
        jerk_norms.append(np.linalg.norm(j, axis=-1))

        dp = np.diff(p, axis=0)
        tv_vals.append(float(np.mean(np.linalg.norm(np.diff(dp, axis=0), axis=-1))))

        # High-frequency energy in velocity spectrum (upper half of FFT frequencies)
        spec = np.abs(np.fft.rfft(v, axis=0)) ** 2
        total_e = float(np.sum(spec)) + 1e-12
        hf_e = float(np.sum(spec[len(spec) // 2 :]))
        hf_ratios.append(hf_e / total_e)

    all_v = np.concatenate(vel_norms)
    all_a = np.concatenate(acc_norms)
    all_j = np.concatenate(jerk_norms)

    # Angular jerk from unit quaternions (if SE(3) poses)
    ang_jerk_rms = 0.0
    if quat_slices:
        ang_jerks = []
        for qsl in quat_slices:
            q = traj[:, qsl].copy()
            norms = np.linalg.norm(q, axis=-1, keepdims=True)
            q = q / np.clip(norms, 1e-8, None)
            # Hemisphere continuity
            for t in range(1, len(q)):
                if np.dot(q[t], q[t - 1]) < 0.0:
                    q[t] = -q[t]
            r = Rotation.from_quat(q)
            r_rel = r[1:] * r[:-1].inv()
            omega = r_rel.as_rotvec() / dt
            alpha = np.diff(omega, axis=0) / dt
            aj = np.diff(alpha, axis=0) / dt
            ang_jerks.append(np.linalg.norm(aj, axis=-1))
        ang_jerk_rms = float(np.sqrt(np.mean(np.concatenate(ang_jerks) ** 2)))

    return {
        "vel_rms": float(np.sqrt(np.mean(all_v**2))),
        "accel_rms": float(np.sqrt(np.mean(all_a**2))),
        "jerk_rms": float(np.sqrt(np.mean(all_j**2))),
        "jerk_peak": float(np.max(all_j)),
        "ang_jerk_rms": ang_jerk_rms,
        "action_delta_tv": float(np.mean(tv_vals)),
        "hf_energy_ratio": float(np.mean(hf_ratios)),
    }


def compute_jerk_suppression_report(
    raw_trajectories: Sequence[np.ndarray],
    smooth_trajectories: Sequence[np.ndarray],
    dt: float = 0.05,
    threshold_pct: float = 75.0,
) -> dict[str, float | bool | int]:
    """Compare raw (unsmoothed) vs smoothed trajectories and compute jitter suppression rates.

    Suppression Rate (%) = (raw_metric - smooth_metric) / max(raw_metric, 1e-9) * 100.
    Passes acceptance criterion when `jerk_rms_suppression_pct >= threshold_pct` (75%).
    """
    if len(raw_trajectories) == 0 or len(smooth_trajectories) == 0:
        raise ValueError("Both raw_trajectories and smooth_trajectories must be non-empty.")

    raw_list = [compute_trajectory_jerk_metrics(t, dt=dt) for t in raw_trajectories]
    smooth_list = [compute_trajectory_jerk_metrics(t, dt=dt) for t in smooth_trajectories]

    keys = ("jerk_rms", "jerk_peak", "accel_rms", "ang_jerk_rms", "action_delta_tv", "hf_energy_ratio")
    raw_avg = {k: float(np.mean([m[k] for m in raw_list])) for k in keys}
    smooth_avg = {k: float(np.mean([m[k] for m in smooth_list])) for k in keys}

    def _pct(r_val: float, s_val: float) -> float:
        if r_val <= 1e-12:
            return 0.0
        return float((r_val - s_val) / r_val * 100.0)

    jerk_rms_supp = _pct(raw_avg["jerk_rms"], smooth_avg["jerk_rms"])
    jerk_peak_supp = _pct(raw_avg["jerk_peak"], smooth_avg["jerk_peak"])
    accel_supp = _pct(raw_avg["accel_rms"], smooth_avg["accel_rms"])
    ang_jerk_supp = _pct(raw_avg["ang_jerk_rms"], smooth_avg["ang_jerk_rms"])
    tv_supp = _pct(raw_avg["action_delta_tv"], smooth_avg["action_delta_tv"])
    hf_supp = _pct(raw_avg["hf_energy_ratio"], smooth_avg["hf_energy_ratio"])

    return {
        "num_raw_episodes": len(raw_trajectories),
        "num_smooth_episodes": len(smooth_trajectories),
        "dt_sec": dt,
        "raw_jerk_rms": round(raw_avg["jerk_rms"], 4),
        "smooth_jerk_rms": round(smooth_avg["jerk_rms"], 4),
        "jerk_rms_suppression_pct": round(jerk_rms_supp, 2),
        "raw_jerk_peak": round(raw_avg["jerk_peak"], 4),
        "smooth_jerk_peak": round(smooth_avg["jerk_peak"], 4),
        "jerk_peak_suppression_pct": round(jerk_peak_supp, 2),
        "raw_accel_rms": round(raw_avg["accel_rms"], 4),
        "smooth_accel_rms": round(smooth_avg["accel_rms"], 4),
        "accel_rms_suppression_pct": round(accel_supp, 2),
        "ang_jerk_suppression_pct": round(ang_jerk_supp, 2),
        "action_tv_suppression_pct": round(tv_supp, 2),
        "hf_energy_suppression_pct": round(hf_supp, 2),
        "threshold_pct": threshold_pct,
        "passed": bool(jerk_rms_supp >= threshold_pct),
    }
