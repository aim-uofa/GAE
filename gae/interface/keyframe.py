"""Sparse Keyframe Extraction & LlamaFactory ShareGPT VLM SFT Formatter (Section 3.1).

Implements:
  - Kinetic keyframe extraction based on gripper kinematic state changes
    (opening / closing interaction events, Section 3.1 & Figure 2).
  - Uniform keyframe sampling baseline (Section 6, Table 12 ablation).
  - Unified ShareGPT SFT formatting compatible with LlamaFactory (Qwen2.5-VL / InternVL3),
    supporting both single-arm and dual-arm (L_n / R_n) demonstrations.
"""

from __future__ import annotations

import json
from typing import Any, Optional, Sequence

import numpy as np


def extract_keyframes_kinetic(
    ee_poses: np.ndarray,
    gripper_states: np.ndarray,
    num_waypoints: int = 5,
    gripper_change_thresh: float = 0.4,
    curvature_rdp: bool = False,
) -> np.ndarray:
    """Extract sparse keyframe indices centered on gripper kinematic state changes (Section 3.1).

    Always includes the start frame (0), all gripper open/close transition frames,
    and the terminal frame (T-1), filling remaining budget up to `num_waypoints`
    by subdividing the longest trajectory segments (or via Ramer-Douglas-Peucker
    curvature extrema + gripper transition brackets when `curvature_rdp=True`).
    """
    T = len(ee_poses)
    if T == 0:
        return np.zeros(0, dtype=np.int64)
    if T <= num_waypoints:
        return np.arange(T, dtype=np.int64)

    grips = np.asarray(gripper_states, dtype=np.float64).reshape(-1)
    change_pts = np.where(np.abs(np.diff(grips)) >= gripper_change_thresh)[0] + 1

    if curvature_rdp:
        sel = {0, T - 1}
        for c in change_pts.tolist():
            for off in (-1, 0, 1):
                if 0 <= c + off < T:
                    sel.add(int(c + off))
        selected = sorted(sel)
    else:
        selected = sorted(set([0, T - 1] + change_pts.tolist()))

    # If more transition frames than budget, keep start, end, and evenly spaced transitions
    if len(selected) > num_waypoints:
        interior = selected[1:-1]
        keep_idx = np.linspace(0, len(interior) - 1, num_waypoints - 2).round().astype(int)
        selected = [0] + [interior[i] for i in keep_idx] + [T - 1]

    pos = np.asarray(ee_poses[:, :3], dtype=np.float64)
    if curvature_rdp:
        # Ramer-Douglas-Peucker maximum perpendicular deviation preserves exact grasp corners & rims
        while len(selected) < num_waypoints:
            best_err = -1.0
            best_idx = None
            for a, b in zip(selected[:-1], selected[1:]):
                if b - a <= 1:
                    continue
                seg = pos[b] - pos[a]
                L2 = float(np.dot(seg, seg)) + 1e-12
                rel = pos[a + 1 : b] - pos[a]
                t_proj = np.clip(np.dot(rel, seg) / L2, 0.0, 1.0)[:, None]
                perp = np.linalg.norm(rel - t_proj * seg[None, :], axis=1)
                span_bonus = 0.0004 * np.minimum(np.arange(1, b - a), np.arange(b - a - 1, 0, -1))
                errs = perp + span_bonus
                k = int(np.argmax(errs))
                if errs[k] > best_err:
                    best_err = float(errs[k])
                    best_idx = a + 1 + k
            if best_idx is None:
                break
            selected.append(best_idx)
            selected.sort()
        return np.asarray(selected, dtype=np.int64)

    # Fill remaining slots by bisecting the longest geometric span
    while len(selected) < num_waypoints:
        best_gap_score = -1.0
        best_mid = None
        for a, b in zip(selected[:-1], selected[1:]):
            if b - a <= 1:
                continue
            mid = (a + b) // 2
            # Score by arc-length / chord span
            gap_score = float(np.linalg.norm(pos[b] - pos[a])) + 0.01 * (b - a)
            if gap_score > best_gap_score:
                best_gap_score = gap_score
                best_mid = mid
        if best_mid is None:
            break
        selected.append(best_mid)
        selected.sort()

    return np.asarray(selected, dtype=np.int64)


def extract_keyframes_uniform(
    trajectory_len: int,
    num_waypoints: int = 5,
) -> np.ndarray:
    """Uniformly sample `num_waypoints` keyframe indices (Section 6, Table 12 ablation)."""
    if trajectory_len <= 0:
        return np.zeros(0, dtype=np.int64)
    if trajectory_len <= num_waypoints:
        return np.arange(trajectory_len, dtype=np.int64)
    return np.linspace(0, trajectory_len - 1, num_waypoints).round().astype(np.int64)


def format_llamafactory_sft_sample(
    image_path: str,
    instruction: str,
    waypoints_uvd: Sequence[Sequence[float]],
    target_quat: Sequence[float],
    gripper_states: Optional[Sequence[float]] = None,
    arm: str = "single",
    right_waypoints_uvd: Optional[Sequence[Sequence[float]]] = None,
    right_target_quat: Optional[Sequence[float]] = None,
    right_gripper_states: Optional[Sequence[float]] = None,
) -> dict[str, Any]:
    """Format a sparse 3D pose guidance sample into LlamaFactory ShareGPT JSON (Appendix D).

    Matches GAE's unified camera-frame VLM output format:
      - 2D anchor point + depth -> sparse 3D waypoints [(u, v, d), ...]
      - Target end-effector quaternion [qx, qy, qz, qw]
      - Gripper state per keyframe (0=open, 1=closed)
      - Supports both single-arm and dual-arm (left L_n / right R_n) embodiments.
    """
    def _pack_arm(wps, quat, grips) -> dict[str, Any]:
        grips = grips if grips is not None else [0.0] * len(wps)
        return {
            "anchor_2d": [int(round(wps[0][0])), int(round(wps[0][1]))] if len(wps) > 0 else [],
            "waypoints_3d": [
                {
                    "uvd": [int(round(w[0])), int(round(w[1])), round(float(w[2]), 3)],
                    "gripper": int(round(float(g))),
                }
                for w, g in zip(wps, grips)
            ],
            "target_quat": [round(float(x), 4) for x in quat],
        }

    if arm == "dual" and right_waypoints_uvd is not None and right_target_quat is not None:
        payload = {
            "left_arm": _pack_arm(waypoints_uvd, target_quat, gripper_states),
            "right_arm": _pack_arm(right_waypoints_uvd, right_target_quat, right_gripper_states),
        }
        arm_prompt = "dual-arm (left_arm and right_arm)"
    else:
        payload = _pack_arm(waypoints_uvd, target_quat, gripper_states)
        arm_prompt = "single-arm"

    user_prompt = (
        f"<image>\nTask: {instruction.strip()}\n"
        f"Predict the sparse camera-frame 3D end-effector waypoints (u, v, depth_m), "
        f"gripper states, and target orientation quaternion for {arm_prompt} execution in JSON."
    )
    assistant_reply = f"```json\n{json.dumps(payload)}\n```"

    return {
        "images": [image_path],
        "conversations": [
            {"from": "human", "value": user_prompt},
            {"from": "gpt", "value": assistant_reply},
        ],
    }
