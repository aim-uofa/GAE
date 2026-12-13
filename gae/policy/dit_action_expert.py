"""Standalone >=1B Continuous Action Diffusion Transformer (GAE-DiT-1B).

Implements a standalone Diffusion Transformer (DiT) continuous action expert with
adaLN-Zero conditioning, Flash/SDPA self-attention, Geometry-Aware PointNetV2
(512-pt uncolored foreground point clouds), multi-step 3D B-spline guidance,
and two-stage APPF compatibility (Stage 1 masked pointcloud -> Stage 2 unmasked
pointcloud with tanh residual gating).

Preset `1b` (`hidden_dim=1536, num_layers=24, num_heads=24`):
  - Standalone continuous action Transformer with **1.03B+ parameters** (>= 1B acceptance target)
  - Parallel 8-step SE(3) action chunk generation with 10-step DDIM denoising
  - Supports single-arm 8D SE(3), dual-arm 16D SE(3), and dexterous 20D+ action spaces
  - Optimized for BF16 training on H20 and W8A8/INT8 deployment (>=30 Hz, <=33 ms, <=34 GB VRAM)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .diffusion_policy import _align_quaternions_to_ref, _cosine_beta_schedule
from .encoders import GuidancePoseEncoder, PointNetEncoder, PointNetV2Encoder, StateEncoder


@dataclass
class GAEDiTConfig:
    """Configuration for standalone Continuous Action Diffusion Transformer (GAE-DiT)."""

    action_dim: int = 8                     # 8D single-arm, 16D dual-arm, or 20D+ dexterous
    state_dim: int = 8                      # Proprioceptive state S_t
    guidance_dim: int = 8                   # Sparse 3D B-spline guidance pose P_g
    guidance_horizon: int = 4               # Multi-step spline lookahead horizon
    action_chunk: int = 8                   # Parallel 8-step action chunk
    num_points: int = 512                   # 512 uncolored foreground points O_pcd
    pcd_embed_dim: int = 256
    state_embed_dim: int = 128
    guidance_embed_dim: int = 128
    hidden_dim: int = 1536                  # 1536 x 24 layers -> 1.03B+ parameters (>=1B target!)
    num_layers: int = 24
    num_heads: int = 24
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    num_train_timesteps: int = 500
    num_inference_steps: int = 10
    prediction_type: str = "sample"         # "sample" (DP3 default), "v_prediction", or "epsilon"
    pcd_encoder_type: str = "pointnet_v2"
    use_pcd_gate: bool = True
    pcd_gate_init: float = 0.02
    guidance_noise_scale: float = 0.10
    guidance_noise_max_scale: Optional[float] = None
    guidance_noise_heavy_prob: float = 0.25
    state_jitter_std: float = 0.0
    pointcloud_jitter_std: float = 0.003
    relative_action: bool = True
    relative_guidance: bool = True
    relative_pcd_z: bool = True

    @classmethod
    def from_preset(cls, preset: str = "1b", **overrides) -> "GAEDiTConfig":
        presets = {
            "1b": dict(hidden_dim=1536, num_layers=24, num_heads=24, mlp_ratio=4.0),
            "300m": dict(hidden_dim=1024, num_layers=16, num_heads=16, mlp_ratio=4.0),
            "base": dict(hidden_dim=512, num_layers=8, num_heads=8, mlp_ratio=4.0),
            "tiny": dict(hidden_dim=128, num_layers=2, num_heads=4, mlp_ratio=2.0),
        }
        if preset not in presets:
            raise ValueError(f"Unknown preset '{preset}'. Choose from {list(presets.keys())}")
        kw = dict(presets[preset])
        kw.update(overrides)
        return cls(**kw)


class _TimestepEmbedder(nn.Module):
    """Sinusoidal diffusion timestep embedder -> hidden_dim."""

    def __init__(self, hidden_dim: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        w_dtype = self.mlp[0].weight.dtype if hasattr(self.mlp[0], "weight") else self.mlp[0].compute_dtype
        return self.mlp(emb.to(w_dtype))


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTActionBlock(nn.Module):
    """adaLN-Zero Diffusion Transformer block with fused SDPA self-attention."""

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3, bias=True)
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.attn_drop = dropout

        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, hidden_dim, bias=True),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 6 * hidden_dim, bias=True),
        )
        # adaLN-Zero initialization for ultra-stable 1B+ diffusion convergence
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )

        # Self-attention branch
        h = _modulate(self.norm1(x), shift_msa, scale_msa)
        qkv = self.qkv(h).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn_out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop if self.training else 0.0
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, T, D)
        x = x + gate_msa.unsqueeze(1) * self.proj(attn_out)

        # Feed-forward branch
        h2 = _modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h2)
        return x


class _DiTFinalLayer(nn.Module):
    """Final adaLN-Zero projection back to continuous action chunk."""

    def __init__(self, hidden_dim: int, action_dim: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim, bias=True),
        )
        self.linear = nn.Linear(hidden_dim, action_dim, bias=True)
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = _modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


class GAEDiTActionExpert(nn.Module):
    """Standalone Continuous Action Diffusion Transformer (>=1B at `preset='1b'`).

    Drop-in compatible with `APPFTrainer`, `TemporalActionEnsembler`, and all GAE
    single-arm (8D) & dual-arm (16D+) benchmarks.
    """

    def __init__(self, config: Optional[GAEDiTConfig] = None):
        super().__init__()
        self.cfg = config or GAEDiTConfig()
        if self.cfg.prediction_type not in ("sample", "v_prediction", "epsilon"):
            raise ValueError(f"Unsupported prediction_type: {self.cfg.prediction_type}")

        # Point cloud encoder (pure uncolored 3D geometry)
        if self.cfg.pcd_encoder_type == "pointnet_v2":
            pcd_in_ch = 15 if self.cfg.action_dim >= 16 else 9
            self.pcd_encoder = PointNetV2Encoder(in_channels=pcd_in_ch, out_dim=self.cfg.pcd_embed_dim)
        elif self.cfg.pcd_encoder_type == "pointnet_v1":
            self.pcd_encoder = PointNetEncoder(in_channels=3, out_dim=self.cfg.pcd_embed_dim)
        else:
            raise ValueError(f"Unsupported pcd_encoder_type: {self.cfg.pcd_encoder_type}")

        if self.cfg.use_pcd_gate:
            self.pcd_gate = nn.Parameter(torch.full((self.cfg.pcd_embed_dim,), float(self.cfg.pcd_gate_init)))
        else:
            self.register_parameter("pcd_gate", None)

        self.state_encoder = StateEncoder(self.cfg.state_dim, out_dim=self.cfg.state_embed_dim)
        g_in_dim = self.cfg.guidance_dim * self.cfg.guidance_horizon
        g_hidden = max(128, min(512, g_in_dim * 4))
        self.guidance_encoder = GuidancePoseEncoder(g_in_dim, hidden_dim=g_hidden, out_dim=self.cfg.guidance_embed_dim)

        global_cond_dim = self.cfg.state_embed_dim + self.cfg.guidance_embed_dim + self.cfg.pcd_embed_dim
        self.cond_proj = nn.Sequential(
            nn.Linear(global_cond_dim, self.cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.cfg.hidden_dim, self.cfg.hidden_dim),
        )
        self.time_embedder = _TimestepEmbedder(self.cfg.hidden_dim)

        # Action token embedding + learned temporal positional embedding for 8-step chunk
        self.action_in_proj = nn.Linear(self.cfg.action_dim, self.cfg.hidden_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.cfg.action_chunk, self.cfg.hidden_dim))
        nn.init.normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList(
            [
                DiTActionBlock(
                    hidden_dim=self.cfg.hidden_dim,
                    num_heads=self.cfg.num_heads,
                    mlp_ratio=self.cfg.mlp_ratio,
                    dropout=self.cfg.dropout,
                )
                for _ in range(self.cfg.num_layers)
            ]
        )
        self.final_layer = _DiTFinalLayer(self.cfg.hidden_dim, self.cfg.action_dim)

        # DDPM/DDIM schedule buffers
        betas = _cosine_beta_schedule(self.cfg.num_train_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

        # Action & state normalizers
        self.register_buffer("act_mean", torch.zeros(self.cfg.action_dim))
        self.register_buffer("act_std", torch.ones(self.cfg.action_dim))
        self.register_buffer("state_mean", torch.zeros(self.cfg.state_dim))
        self.register_buffer("state_std", torch.ones(self.cfg.state_dim))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def set_normalizer(
        self,
        act_mean: torch.Tensor,
        act_std: torch.Tensor,
        state_mean: Optional[torch.Tensor] = None,
        state_std: Optional[torch.Tensor] = None,
    ) -> None:
        self.act_mean.copy_(act_mean.to(self.act_mean.device))
        self.act_std.copy_(torch.clamp(act_std.to(self.act_std.device), min=1e-4))
        if state_mean is not None:
            self.state_mean.copy_(state_mean.to(self.state_mean.device))
        if state_std is not None:
            self.state_std.copy_(torch.clamp(state_std.to(self.state_std.device), min=1e-4))

    def _to_policy_target(self, state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        if self.cfg.relative_action and state.shape[-1] == actions.shape[-1]:
            aligned = _align_quaternions_to_ref(actions, state, self.cfg.action_dim)
            delta = aligned - state.unsqueeze(1)
            if self.cfg.action_dim == 8:
                delta[..., 7] = actions[..., 7]
            elif self.cfg.action_dim == 16:
                delta[..., 7] = actions[..., 7]
                delta[..., 15] = actions[..., 15]
            raw = delta
        else:
            raw = actions
        return (raw - self.act_mean) / self.act_std

    def _from_policy_target(self, state: torch.Tensor, norm_actions: torch.Tensor) -> torch.Tensor:
        raw = norm_actions * self.act_std + self.act_mean
        if self.cfg.relative_action and state.shape[-1] == raw.shape[-1]:
            abs_act = raw + state.unsqueeze(1)
            if self.cfg.action_dim == 8:
                abs_act[..., 7] = torch.clamp(raw[..., 7], 0.0, 1.0)
                q = abs_act[..., 3:7]
                abs_act[..., 3:7] = q / torch.clamp(q.norm(dim=-1, keepdim=True), min=1e-6)
            elif self.cfg.action_dim == 16:
                abs_act[..., 7] = torch.clamp(raw[..., 7], 0.0, 1.0)
                abs_act[..., 15] = torch.clamp(raw[..., 15], 0.0, 1.0)
                for sl in (slice(3, 7), slice(11, 15)):
                    q = abs_act[..., sl]
                    abs_act[..., sl] = q / torch.clamp(q.norm(dim=-1, keepdim=True), min=1e-6)
            return abs_act
        return raw

    def _build_pcd_features(
        self,
        pointcloud: torch.Tensor,
        state: torch.Tensor,
        guidance_xyz: torch.Tensor,
        guidance_xyz_right: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.cfg.pcd_encoder_type == "pointnet_v1":
            return (pointcloud - state[:, :3].unsqueeze(1)) * 4.0

        ee_xyz = state[:, :3].unsqueeze(1)
        g_xyz = guidance_xyz.unsqueeze(1)
        rel_ee = (pointcloud - ee_xyz) * 4.0
        dist_ee = torch.norm(rel_ee, dim=-1, keepdim=True)
        rel_g = (pointcloud - g_xyz) * 4.0
        dist_g = torch.norm(rel_g, dim=-1, keepdim=True)
        if self.cfg.relative_pcd_z:
            z_min = pointcloud[:, :, 2:3].min(dim=1, keepdim=True).values
            z_feat = (pointcloud[:, :, 2:3] - z_min) * 2.0
        else:
            z_feat = pointcloud[:, :, 2:3] * 2.0

        if self.cfg.action_dim >= 16 and state.shape[-1] >= 11:
            ee_r = state[:, 8:11].unsqueeze(1)
            rel_ee_r = (pointcloud - ee_r) * 4.0
            dist_ee_r = torch.norm(rel_ee_r, dim=-1, keepdim=True)
            if guidance_xyz_right is not None:
                rel_gr = (pointcloud - guidance_xyz_right.unsqueeze(1)) * 4.0
                dist_gr = torch.norm(rel_gr, dim=-1, keepdim=True)
            else:
                rel_gr = rel_ee_r
                dist_gr = dist_ee_r
            return torch.cat(
                [rel_ee, dist_ee, rel_g, dist_g, z_feat, rel_ee_r, dist_ee_r, dist_gr, rel_gr[:, :, :1]],
                dim=-1,
            )

        return torch.cat([rel_ee, dist_ee, rel_g, dist_g, z_feat], dim=-1)

    def encode_condition(
        self,
        state: torch.Tensor,
        guidance_pose: torch.Tensor,
        pointcloud: Optional[torch.Tensor] = None,
        mask_pointcloud: bool = False,
        apply_guidance_noise: bool = False,
        noise_scale_override: Optional[float] = None,
    ) -> torch.Tensor:
        """Compute conditioning embedding projected to `hidden_dim` (computed ONCE per chunk!)."""
        B = state.shape[0]
        device = state.device

        g_seq = guidance_pose.unsqueeze(1) if guidance_pose.ndim == 2 else guidance_pose
        K, Dg = g_seq.shape[1], g_seq.shape[2]

        norm_state = (state - self.state_mean) / self.state_std
        if self.cfg.relative_guidance and Dg == state.shape[-1]:
            g_aligned = _align_quaternions_to_ref(g_seq, state, Dg)
            rel_guidance = g_aligned - state.unsqueeze(1)
            if Dg == 8:
                rel_guidance[..., 7] = g_seq[..., 7]
            elif Dg == 16:
                rel_guidance[..., 7] = g_seq[..., 7]
                rel_guidance[..., 15] = g_seq[..., 15]
            denom = torch.clamp(self.act_std, min=0.05) if Dg == self.cfg.action_dim else torch.clamp(self.state_std, min=0.05)
            norm_guidance = rel_guidance / denom
        else:
            norm_guidance = (g_seq - self.state_mean.unsqueeze(0)) / self.state_std.unsqueeze(0)
            denom = self.state_std

        scale = self.cfg.guidance_noise_scale if noise_scale_override is None else noise_scale_override
        g_xyz_for_pcd = g_seq[:, -1, :3]
        g_xyz_r_for_pcd = g_seq[:, -1, 8:11] if Dg >= 16 else None
        if apply_guidance_noise and scale > 0.0:
            if (not mask_pointcloud) and self.cfg.guidance_noise_max_scale is not None and self.cfg.guidance_noise_max_scale > scale:
                log_lo = math.log(scale)
                log_hi = math.log(self.cfg.guidance_noise_max_scale)
                rand_scales = torch.exp(torch.empty((B, 1, 1), device=device, dtype=norm_guidance.dtype).uniform_(log_lo, log_hi))
                use_heavy = torch.rand((B, 1, 1), device=device) < float(self.cfg.guidance_noise_heavy_prob)
                per_sample_scale = torch.where(use_heavy, rand_scales, torch.full_like(rand_scales, scale))
            else:
                per_sample_scale = scale
            base_noise = torch.randn((B, 1, Dg), device=device, dtype=norm_guidance.dtype) * per_sample_scale
            step_noise = torch.randn_like(norm_guidance) * (0.25 * per_sample_scale) if K > 1 else 0.0
            noise = base_noise + step_noise
            if Dg == 8:
                noise[..., 3:7] *= 0.2
                noise[..., 7] = 0.0
            elif Dg == 16:
                noise[..., 3:7] *= 0.2
                noise[..., 7] = 0.0
                noise[..., 11:15] *= 0.2
                noise[..., 15] = 0.0
            norm_guidance = norm_guidance + noise
            if Dg >= 3:
                g_xyz_for_pcd = g_xyz_for_pcd + noise[:, -1, :3] * denom[:3]
            if Dg >= 16:
                g_xyz_r_for_pcd = g_xyz_r_for_pcd + noise[:, -1, 8:11] * denom[8:11]

        enc_dtype = self.state_encoder.net[0].weight.dtype if hasattr(self.state_encoder.net[0], "weight") else self.state_encoder.net[0].weight_scale.dtype
        f_s = self.state_encoder(norm_state.to(enc_dtype))
        f_g = self.guidance_encoder(norm_guidance.reshape(B, K * Dg).to(enc_dtype))

        if mask_pointcloud or pointcloud is None:
            f_pc = torch.zeros((B, self.cfg.pcd_embed_dim), device=device, dtype=f_s.dtype)
        else:
            pcd_in = pointcloud
            if self.training and self.cfg.pointcloud_jitter_std > 0.0:
                pcd_in = pcd_in + torch.randn_like(pcd_in) * self.cfg.pointcloud_jitter_std
            pcd_feats = self._build_pcd_features(pcd_in, state, g_xyz_for_pcd, g_xyz_r_for_pcd)
            f_pc = self.pcd_encoder(pcd_feats.to(enc_dtype))
            if self.pcd_gate is not None:
                f_pc = torch.tanh(self.pcd_gate).to(f_pc.dtype).unsqueeze(0) * f_pc

        cond_cat = torch.cat([f_s, f_g, f_pc], dim=-1)
        return self.cond_proj(cond_cat)

    def denoise_step(self, x: torch.Tensor, timesteps: torch.Tensor, cond_embed: torch.Tensor) -> torch.Tensor:
        """Single forward pass of the DiT backbone for action chunk `(B, action_chunk, action_dim)`."""
        h = self.action_in_proj(x) + self.pos_embed
        c = cond_embed + self.time_embedder(timesteps)
        for blk in self.blocks:
            h = blk(h, c)
        return self.final_layer(h, c)

    def compute_loss(
        self,
        state: torch.Tensor,
        guidance_pose: torch.Tensor,
        actions: torch.Tensor,
        pointcloud: Optional[torch.Tensor] = None,
        mask_pointcloud: bool = False,
        guidance_noise_scale: Optional[float] = None,
    ) -> torch.Tensor:
        B = actions.shape[0]
        device = actions.device

        state_in = state
        if self.training and self.cfg.state_jitter_std > 0.0 and self.cfg.relative_action:
            jitter = torch.zeros_like(state)
            jitter[:, :3] = torch.randn((B, 3), device=device, dtype=state.dtype) * self.cfg.state_jitter_std
            if self.cfg.action_dim >= 16 and state.shape[-1] >= 11:
                jitter[:, 8:11] = torch.randn((B, 3), device=device, dtype=state.dtype) * self.cfg.state_jitter_std
            state_in = state + jitter

        a0 = self._to_policy_target(state_in, actions)
        k = torch.randint(0, self.cfg.num_train_timesteps, (B,), device=device, dtype=torch.long)
        eps = torch.randn_like(a0)

        sqrt_alpha_bar = self.sqrt_alphas_cumprod[k].view(B, 1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[k].view(B, 1, 1)
        ak = sqrt_alpha_bar * a0 + sqrt_one_minus * eps

        cond_embed = self.encode_condition(
            state=state_in,
            guidance_pose=guidance_pose,
            pointcloud=pointcloud,
            mask_pointcloud=mask_pointcloud,
            apply_guidance_noise=True,
            noise_scale_override=guidance_noise_scale,
        )
        model_out = self.denoise_step(ak, k, cond_embed)

        if self.cfg.prediction_type == "sample":
            target = a0
        elif self.cfg.prediction_type == "v_prediction":
            target = sqrt_alpha_bar * eps - sqrt_one_minus * a0
        else:
            target = eps
        return F.mse_loss(model_out, target)

    @torch.no_grad()
    def predict_action(
        self,
        state: torch.Tensor,
        guidance_pose: torch.Tensor,
        pointcloud: Optional[torch.Tensor] = None,
        mask_pointcloud: bool = False,
        num_inference_steps: Optional[int] = None,
        eta: float = 0.0,
        generator: Optional[torch.Generator] = None,
        num_samples: int = 1,
    ) -> torch.Tensor:
        """Parallel 8-step action chunk generation via 10-step DDIM denoising.

        When `num_samples > 1`, runs `K` parallel DDIM samples in a single batched GPU pass
        and averages them at the exact current timestep (zero-lag variance reduction).
        """
        self.eval()
        B = state.shape[0]
        K = max(int(num_samples), 1)
        device = state.device
        steps = num_inference_steps or self.cfg.num_inference_steps
        param_dtype = (
            self.action_in_proj.weight.dtype
            if hasattr(self.action_in_proj, "weight")
            else self.action_in_proj.weight_scale.dtype
        )

        cond_embed = self.encode_condition(
            state=state,
            guidance_pose=guidance_pose,
            pointcloud=pointcloud,
            mask_pointcloud=mask_pointcloud,
            apply_guidance_noise=False,
        )
        if K > 1:
            cond_embed = cond_embed.repeat_interleave(K, dim=0)

        step_ratio = max(self.cfg.num_train_timesteps // steps, 1)
        ts = (torch.arange(0, steps, device=device, dtype=torch.long) * step_ratio).flip(0)
        x = torch.randn(
            (B * K, self.cfg.action_chunk, self.cfg.action_dim),
            device=device,
            dtype=torch.float32,
            generator=generator,
        )

        for i, t_cur in enumerate(ts):
            t_batch = torch.full((B * K,), int(t_cur.item()), device=device, dtype=torch.long)
            model_out = self.denoise_step(x.to(param_dtype), t_batch, cond_embed.to(param_dtype)).float()

            alpha_bar_t = self.alphas_cumprod[t_cur]
            sqrt_alpha_t = torch.sqrt(alpha_bar_t)
            sqrt_one_minus_t = torch.sqrt(torch.clamp(1.0 - alpha_bar_t, min=1e-8))
            alpha_bar_prev = self.alphas_cumprod[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=device)

            if self.cfg.prediction_type == "sample":
                pred_x0 = torch.clamp(model_out, -5.0, 5.0)
                eps_pred = (x - sqrt_alpha_t * pred_x0) / sqrt_one_minus_t
            elif self.cfg.prediction_type == "v_prediction":
                pred_x0 = torch.clamp(sqrt_alpha_t * x - sqrt_one_minus_t * model_out, -5.0, 5.0)
                eps_pred = sqrt_alpha_t * model_out + sqrt_one_minus_t * x
            else:
                eps_pred = model_out
                pred_x0 = torch.clamp((x - sqrt_one_minus_t * eps_pred) / sqrt_alpha_t, -5.0, 5.0)

            if i + 1 == len(ts):
                x = pred_x0
            else:
                sigma = eta * torch.sqrt(
                    torch.clamp(
                        (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t) * (1.0 - alpha_bar_t / alpha_bar_prev),
                        min=0.0,
                    )
                )
                dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev - sigma**2, min=0.0)) * eps_pred
                noise = torch.randn(x.shape, device=device, generator=generator) if sigma > 0.0 else 0.0
                x = torch.sqrt(alpha_bar_prev) * pred_x0 + dir_xt + sigma * noise

        if K > 1:
            x = x.reshape(B, K, self.cfg.action_chunk, self.cfg.action_dim).mean(dim=1)
        return self._from_policy_target(state.float(), x)
