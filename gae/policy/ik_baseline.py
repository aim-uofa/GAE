"""Direct `VLM + IK` Baseline (Section 3.3 & Section 6 Table 7).

Directly tracks the B-spline interpolated SE(3) poses predicted by the VLM via
inverse kinematics / Cartesian pose tracking WITHOUT point cloud observation or
learned collision avoidance. Used in GAE's paper ablations to measure the gain
of the Generalizable Action Expert under depth noise and cluttered obstacles.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from gae.interface.spline import normalize_quaternion


class VLMIKBaseline:
    """Direct SE(3) pose tracker from current state to B-spline guidance pose P_g."""

    def __init__(self, action_chunk: int = 8):
        self.action_chunk = action_chunk

    def predict_action(
        self,
        state: np.ndarray,
        guidance_pose: np.ndarray,
    ) -> np.ndarray:
        """Generate an (action_chunk, D) SE(3) pose chunk directly tracking `guidance_pose`."""
        s = np.asarray(state, dtype=np.float64).reshape(-1)
        g = np.asarray(guidance_pose, dtype=np.float64).reshape(-1)
        D = len(s)
        alphas = np.linspace(1.0 / self.action_chunk, 1.0, self.action_chunk)

        if D == 8:
            return self._interp_arm(s, g, alphas).astype(np.float32)
        if D == 16:
            left = self._interp_arm(s[:8], g[:8], alphas)
            right = self._interp_arm(s[8:], g[8:], alphas)
            return np.concatenate([left, right], axis=1).astype(np.float32)
        return ((1.0 - alphas[:, None]) * s[None, :] + alphas[:, None] * g[None, :]).astype(np.float32)

    @staticmethod
    def _interp_arm(s: np.ndarray, g: np.ndarray, alphas: np.ndarray) -> np.ndarray:
        pos = (1.0 - alphas[:, None]) * s[:3][None, :] + alphas[:, None] * g[:3][None, :]
        q0 = normalize_quaternion(s[3:7]).astype(np.float64)
        q1 = normalize_quaternion(g[3:7]).astype(np.float64)
        slerp = Slerp([0.0, 1.0], Rotation.from_quat(np.stack([q0, q1])))
        quats = normalize_quaternion(slerp(alphas).as_quat()).astype(np.float64)
        grip = np.where(alphas >= 0.5, g[7], s[7])[:, None]
        return np.concatenate([pos, quats, grip], axis=1)
