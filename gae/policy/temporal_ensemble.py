"""Exponentially-weighted Temporal Action Ensembling for SE(3) Diffusion Policies.

Implements ACT / Diffusion Policy temporal ensembling in SE(3) pose space:
  - Maintains a rolling buffer of overlapping action chunks predicted at consecutive
    closed-loop control steps.
  - Combines all predictions targeting the current timestep `t` with exponential
    recency weights w_i = exp(-m * age_i).
  - Performs hemisphere-aligned weighted quaternion averaging (re-normalized onto S^3)
    for both single-arm (8D) and dual-arm (16D) pose spaces so orientation chunks blend
    smoothly without antipodal cancellation.
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np


def _blend_se3_poses(poses: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted average of K SE(3)+gripper poses (K, D) -> (D,) with quaternion alignment."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.maximum(w.sum(), 1e-12)
    arr = np.asarray(poses, dtype=np.float64)
    D = arr.shape[-1]

    out = np.sum(arr * w[:, None], axis=0)

    def _avg_quat(q_arr: np.ndarray) -> np.ndarray:
        # Align all quaternions to the highest-weight (most recent) reference quaternion
        ref = q_arr[int(np.argmax(w))]
        dots = np.sum(q_arr * ref[None, :], axis=-1)
        aligned = np.where(dots[:, None] < 0.0, -q_arr, q_arr)
        q_mean = np.sum(aligned * w[:, None], axis=0)
        norm = float(np.linalg.norm(q_mean))
        if norm < 1e-8:
            q_mean = ref.copy()
        else:
            q_mean = q_mean / norm
        if q_mean[3] < 0.0:
            q_mean = -q_mean
        return q_mean

    if D == 8:
        out[3:7] = _avg_quat(arr[:, 3:7])
        out[7] = float(np.clip(out[7], 0.0, 1.0))
    elif D == 16:
        out[3:7] = _avg_quat(arr[:, 3:7])
        out[7] = float(np.clip(out[7], 0.0, 1.0))
        out[11:15] = _avg_quat(arr[:, 11:15])
        out[15] = float(np.clip(out[15], 0.0, 1.0))
    return out.astype(np.float32)


class TemporalActionEnsembler:
    """Rolling exponential temporal ensembler supporting single or batched SE(3) rollouts.

    Args:
        action_chunk: Length H of predicted action chunks.
        action_dim: Action dimensionality (8 for single-arm, 16 for dual-arm, or arbitrary).
        decay: Exponential decay factor m >= 0 in w_age = exp(-m * age).
               Larger `decay` trusts newer predictions more; `decay=0` is uniform average.
        batch_size: Number of parallel rollout environments (default: 1).
    """

    def __init__(
        self,
        action_chunk: int = 8,
        action_dim: int = 8,
        decay: float = 0.5,
        batch_size: int = 1,
        chunk_savgol_smooth: bool = False,
    ):
        self.action_chunk = int(action_chunk)
        self.action_dim = int(action_dim)
        self.decay = float(decay)
        self.batch_size = int(batch_size)
        self.chunk_savgol_smooth = bool(chunk_savgol_smooth)
        self._history: deque[tuple[int, np.ndarray]] = deque(maxlen=self.action_chunk)
        self._step = 0

    def reset(self, batch_size: Optional[int] = None) -> None:
        """Clear ensembling buffer at episode reset."""
        if batch_size is not None:
            self.batch_size = int(batch_size)
        self._history.clear()
        self._step = 0

    def update(self, action_chunk: np.ndarray, step: Optional[int] = None) -> np.ndarray:
        """Register a newly predicted chunk and return the ensembled action for the current step.

        Args:
            action_chunk: (H, D) for single rollout or (B, H, D) for batched rollout.
            step: Optional explicit integer timestep. If omitted, auto-increments by 1.

        Returns:
            Ensembled action of shape (D,) if input was 2D, else (B, D).
        """
        arr = np.asarray(action_chunk, dtype=np.float32)
        unbatched = arr.ndim == 2
        if unbatched:
            arr = arr[None, :, :]
        B, H, D = arr.shape
        if self.chunk_savgol_smooth and H >= 7:
            from scipy.signal import savgol_filter

            arr = arr.copy()
            xyz_slices = (slice(0, 3),) if D == 8 else ((slice(0, 3), slice(8, 11)) if D >= 16 else (slice(0, min(D, 3)),))
            for sl in xyz_slices:
                arr[:, :, sl] = savgol_filter(arr[:, :, sl], window_length=7, polyorder=2, axis=1)
        t = self._step if step is None else int(step)
        self._history.append((t, arr.copy()))

        # Gather all valid predictions targeting timestep `t`
        preds_per_entry: list[np.ndarray] = []
        weights: list[float] = []
        for t_pred, chunk in self._history:
            offset = t - t_pred
            if 0 <= offset < chunk.shape[1]:
                preds_per_entry.append(chunk[:, offset, :])  # (B, D)
                age = float(offset)
                weights.append(float(np.exp(-self.decay * age)))

        w_arr = np.asarray(weights, dtype=np.float64)
        stacked = np.stack(preds_per_entry, axis=1)  # (B, K, D)
        out = np.empty((B, D), dtype=np.float32)
        for b in range(B):
            out[b] = _blend_se3_poses(stacked[b], w_arr)

        if step is None:
            self._step += 1
        else:
            self._step = t + 1

        return out[0] if unbatched else out
