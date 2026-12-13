"""Conditioning Encoders for the Generalizable Action Expert (Section 3.3, Figure 2).

GAE encodes three conditioning modalities:
  1. Uncolored 512-point foreground point cloud O_pcd -> PointNet / PointNetV2 -> f_t^{pc}
  2. Robot proprioceptive state S_t                  -> MLP                  -> f_t^{s}
  3. Guidance pose(s) P_g sampled from B-spline      -> MLP                  -> f_t^{g}

Combined conditioning vector:
    f_t^A = concat(f_t^s, f_t^g, f_t^{pc})
During APPF Stage 1 (Action Pre-training), f_t^{pc} is masked to zeros so the
policy masters trajectory tracking before Stage 2 pointcloud fine-tuning.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PointNetEncoder(nn.Module):
    """Lightweight PointNet V1 encoder over uncolored 3D point clouds (B, N=512, C) -> (B, out_dim)."""

    def __init__(
        self,
        in_channels: int = 3,
        hidden_dims: tuple[int, ...] = (64, 128, 256),
        out_dim: int = 128,
        use_layernorm: bool = True,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        c_in = in_channels
        for h in hidden_dims:
            layers.append(nn.Linear(c_in, h))
            if use_layernorm:
                layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU(inplace=True))
            c_in = h
        self.point_mlp = nn.Sequential(*layers)
        self.proj = nn.Sequential(
            nn.Linear(hidden_dims[-1], out_dim),
            nn.LayerNorm(out_dim) if use_layernorm else nn.Identity(),
        )

    def forward(self, pcd: torch.Tensor) -> torch.Tensor:
        """Encode (B, N, C) uncolored point cloud to (B, out_dim) global geometric feature f_t^{pc}."""
        feat = self.point_mlp(pcd)              # (B, N, H)
        pooled = torch.max(feat, dim=1).values  # Symmetric max-pooling -> (B, H)
        return self.proj(pooled)                # (B, out_dim)


class PointNetV2Encoder(nn.Module):
    """Geometry-Aware Local-Global PointNet V2 with Max + Attention Dual Pooling.

    Strictly operates on UNCOLORED 3D point clouds (no RGB), using relative geometric
    descriptors (e.g., p - ee_xyz, ||p - ee_xyz||, p - guidance_xyz, ||p - guidance_xyz||, z).
    Combines:
      1. Local per-point MLP -> broadcast global max context -> Local-Global fusion MLP
      2. Dual symmetric pooling: Max pooling (sharp collision/contact boundaries) +
         learned Soft-Attention pooling (target object & active obstacle geometry)
    """

    def __init__(
        self,
        in_channels: int = 9,
        local_dim: int = 128,
        global_dim: int = 256,
        out_dim: int = 128,
        use_layernorm: bool = True,
    ):
        super().__init__()
        self.local_mlp = nn.Sequential(
            nn.Linear(in_channels, 64),
            nn.LayerNorm(64) if use_layernorm else nn.Identity(),
            nn.Mish(),
            nn.Linear(64, local_dim),
            nn.LayerNorm(local_dim) if use_layernorm else nn.Identity(),
            nn.Mish(),
        )
        self.fusion_mlp = nn.Sequential(
            nn.Linear(local_dim * 2, global_dim),
            nn.LayerNorm(global_dim) if use_layernorm else nn.Identity(),
            nn.Mish(),
            nn.Linear(global_dim, global_dim),
            nn.LayerNorm(global_dim) if use_layernorm else nn.Identity(),
            nn.Mish(),
        )
        self.attn_score = nn.Sequential(
            nn.Linear(global_dim, 64),
            nn.Mish(),
            nn.Linear(64, 1),
        )
        self.proj = nn.Sequential(
            nn.Linear(global_dim * 2, global_dim),
            nn.LayerNorm(global_dim) if use_layernorm else nn.Identity(),
            nn.Mish(),
            nn.Linear(global_dim, out_dim),
            nn.LayerNorm(out_dim) if use_layernorm else nn.Identity(),
        )

    def forward(self, pcd_feats: torch.Tensor) -> torch.Tensor:
        """Encode (B, N, in_channels) pure-geometry point features -> (B, out_dim)."""
        local_f = self.local_mlp(pcd_feats)                        # (B, N, L)
        global_ctx = torch.max(local_f, dim=1, keepdim=True).values.expand_as(local_f)
        fused = self.fusion_mlp(torch.cat([local_f, global_ctx], dim=-1))  # (B, N, G)

        max_pool = torch.max(fused, dim=1).values                  # (B, G)
        attn_logits = self.attn_score(fused)                       # (B, N, 1)
        attn_weights = torch.softmax(attn_logits, dim=1)
        attn_pool = torch.sum(fused * attn_weights, dim=1)         # (B, G)

        return self.proj(torch.cat([max_pool, attn_pool], dim=-1)) # (B, out_dim)


class StateEncoder(nn.Module):
    """MLP encoder mapping proprioceptive state S_t -> f_t^s."""

    def __init__(self, state_dim: int = 8, hidden_dim: int = 128, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class GuidancePoseEncoder(nn.Module):
    """MLP encoder mapping B-spline guidance pose(s) P_g -> f_t^g."""

    def __init__(self, guidance_dim: int = 8, hidden_dim: int = 128, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(guidance_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, guidance_pose: torch.Tensor) -> torch.Tensor:
        return self.net(guidance_pose)
