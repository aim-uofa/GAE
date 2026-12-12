"""Trajectory Planning & Execution Evaluation Metrics (Appendix Table 6).

Implements all 11 trajectory similarity metrics reported in GAE (ICML 2026) Table 6:
  1. cover_precision   (fraction of predicted points within epsilon of reference)
  2. cover_recall      (fraction of reference points within epsilon of predicted)
  3. cover_f1          (harmonic mean of cover_precision and cover_recall)
  4. dtw               (Dynamic Time Warping distance)
  5. endpoint_err      (Euclidean error at final pose)
  6. startpoint_err    (Euclidean error at initial pose)
  7. frechet           (Discrete Frechet distance)
  8. hausdorff         (Directed/symmetric Hausdorff distance)
  9. max_orth_dist     (Max point-to-polyline orthogonal distance)
 10. mean_orth_dist    (Mean point-to-polyline orthogonal distance)
 11. median_orth_dist  (Median point-to-polyline orthogonal distance)
 12. lcss_sim          (Longest Common Subsequence similarity in [0, 1])
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.spatial.distance import cdist


def _dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    n, m = len(a), len(b)
    D = cdist(a, b, metric="euclidean")
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i, j] = D[i - 1, j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m] / max(n + m, 1))


def _discrete_frechet(a: np.ndarray, b: np.ndarray) -> float:
    n, m = len(a), len(b)
    D = cdist(a, b, metric="euclidean")
    ca = np.full((n, m), np.inf, dtype=np.float64)
    ca[0, 0] = D[0, 0]
    for i in range(1, n):
        ca[i, 0] = max(ca[i - 1, 0], D[i, 0])
    for j in range(1, m):
        ca[0, j] = max(ca[0, j - 1], D[0, j])
    for i in range(1, n):
        for j in range(1, m):
            ca[i, j] = max(min(ca[i - 1, j], ca[i - 1, j - 1], ca[i, j - 1]), D[i, j])
    return float(ca[n - 1, m - 1])


def _lcss_similarity(a: np.ndarray, b: np.ndarray, eps: float) -> float:
    n, m = len(a), len(b)
    D = cdist(a, b, metric="euclidean")
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if D[i - 1, j - 1] <= eps:
                dp[i, j] = dp[i - 1, j - 1] + 1
            else:
                dp[i, j] = max(dp[i - 1, j], dp[i, j - 1])
    return float(dp[n, m] / max(min(n, m), 1))


def _point_to_polyline_distances(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    """Compute exact orthogonal distance from each point in `points` to segments of `polyline`."""
    if len(polyline) == 1:
        return np.linalg.norm(points - polyline[0], axis=1)
    segs_a = polyline[:-1]  # (S, D)
    segs_b = polyline[1:]   # (S, D)
    ab = segs_b - segs_a    # (S, D)
    ab_len2 = np.sum(ab * ab, axis=1)  # (S,)
    ab_len2_safe = np.where(ab_len2 < 1e-12, 1.0, ab_len2)

    # Broadcast (N, 1, D) vs (1, S, D)
    ap = points[:, None, :] - segs_a[None, :, :]
    t = np.sum(ap * ab[None, :, :], axis=2) / ab_len2_safe[None, :]
    t = np.clip(t, 0.0, 1.0)
    proj = segs_a[None, :, :] + t[:, :, None] * ab[None, :, :]
    dists = np.linalg.norm(points[:, None, :] - proj, axis=2)
    return np.min(dists, axis=1)


def compute_trajectory_metrics(
    pred_traj: np.ndarray,
    gt_traj: np.ndarray,
    cover_eps: float = 0.03,
) -> dict[str, float]:
    """Compute all Appendix Table 6 geometric trajectory similarity metrics.

    Args:
        pred_traj: (N, D) predicted 2D or 3D trajectory points.
        gt_traj: (M, D) ground-truth reference trajectory points.
        cover_eps: Distance threshold for coverage precision/recall/F1 and LCSS
                   (e.g. 0.03 m in 3D workspace, or 0.05 in normalized 2D coordinates).
    """
    p = np.asarray(pred_traj, dtype=np.float64)
    g = np.asarray(gt_traj, dtype=np.float64)
    if p.ndim != 2 or g.ndim != 2 or p.shape[1] != g.shape[1]:
        raise ValueError(f"Trajectory shape mismatch: pred={p.shape}, gt={g.shape}")

    dist_mat = cdist(p, g, metric="euclidean")
    p_to_g = dist_mat.min(axis=1)
    g_to_p = dist_mat.min(axis=0)

    precision = float(np.mean(p_to_g <= cover_eps))
    recall = float(np.mean(g_to_p <= cover_eps))
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    orth = _point_to_polyline_distances(p, g)

    return {
        "cover_f1": f1,
        "cover_precision": precision,
        "cover_recall": recall,
        "dtw": _dtw_distance(p, g),
        "endpoint_err": float(np.linalg.norm(p[-1] - g[-1])),
        "startpoint_err": float(np.linalg.norm(p[0] - g[0])),
        "frechet": _discrete_frechet(p, g),
        "hausdorff": float(max(p_to_g.max(), g_to_p.max())),
        "max_orth_dist": float(orth.max()),
        "mean_orth_dist": float(orth.mean()),
        "median_orth_dist": float(np.median(orth)),
        "lcss_sim": _lcss_similarity(p, g, eps=cover_eps),
    }


def evaluate_trajectory_batch(
    preds: Sequence[np.ndarray],
    gts: Sequence[np.ndarray],
    cover_eps: float = 0.03,
) -> dict[str, float]:
    """Average all Table 6 metrics across a batch of trajectories."""
    per_sample = [compute_trajectory_metrics(p, g, cover_eps=cover_eps) for p, g in zip(preds, gts)]
    if not per_sample:
        return {}
    keys = per_sample[0].keys()
    return {k: float(np.mean([m[k] for m in per_sample])) for k in keys}
