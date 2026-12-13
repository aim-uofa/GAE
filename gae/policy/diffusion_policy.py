"""Generalizable Action Expert (GAE) Diffusion Policy (Section 3.3 & Appendix A).

Implements all paper specifications + high-precision v2 upgrades:
  - Conv-based 1D Conditional Diffusion Policy (DDPM 500 train steps / DDIM 10 inference steps).
  - Supports `prediction_type` in {"sample", "v_prediction", "epsilon"} (default "sample"
    matching DP3 for high-precision 10-step DDIM trajectory execution).
  - Action space: SE(3) end-effector poses (8D single-arm or 16D dual-arm, or arbitrary DoF),
    chunk length = 8, with antipodal quaternion hemisphere alignment.
  - Conditioning C_A = {S_t, P_g, O_pcd}:
      f_t^A = concat(MLP(S_t), MLP(P_g), PointNet(O_pcd))
    Supports PointNetV2 (9D uncolored local-global geometry + max/attention dual pooling)
    and APPF zero/near-zero initialized residual gating `tanh(pcd_gate)` for zero-forgetting
    Stage 1 -> Stage 2 transfer.
  - Guidance pose noise perturbation during training (Table 3 optimal: noise_scale = 0.10),
    encouraging reliance on point cloud geometry for obstacle avoidance & pose refinement.
  - APPF two-stage training support via `mask_pointcloud`:
      Stage 1 (Action Pre-training): mask_pointcloud=True  -> zero out f_t^{pc}
      Stage 2 (Pointcloud Fine-tuning): mask_pointcloud=False -> unmasked 512-pt O_pcd
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import GuidancePoseEncoder, PointNetEncoder, PointNetV2Encoder, StateEncoder
from .unet1d import ConditionalUnet1D


@dataclass
class GAEPolicyConfig:
    """Configuration matching Table 4 (Appendix A) of GAE (ICML 2026) with v2 upgrades."""

    action_dim: int = 8                     # Single-arm: [x,y,z,qx,qy,qz,qw,grip] (16 for dual-arm)
    state_dim: int = 8                      # Proprioceptive state S_t
    guidance_dim: int = 8                   # Guidance pose P_g sampled from B-spline
    guidance_horizon: int = 1               # 1 = single P_g (default), >1 = multi-step spline lookahead
    action_chunk: int = 8                   # Paper: action chunk = 8 (20 Hz -> 0.4s horizon)
    num_points: int = 512                   # Paper: 512 uncolored foreground points
    pcd_embed_dim: int = 128
    state_embed_dim: int = 64
    guidance_embed_dim: int = 64
    diffusion_step_embed_dim: int = 128
    unet_down_dims: tuple[int, ...] = (128, 256, 512)
    num_train_timesteps: int = 500          # Paper Table 4: 500 training denoising steps
    num_inference_steps: int = 10           # Paper Table 4: 10 DDIM inference steps
    prediction_type: str = "sample"         # "sample" (DP3 default), "v_prediction", or "epsilon"
    pcd_encoder_type: str = "pointnet_v2"   # "pointnet_v2" (local-global + dual pool) or "pointnet_v1"
    use_pcd_gate: bool = True               # APPF gated residual tanh(alpha_pc) for zero-forgetting Stage 2
    pcd_gate_init: float = 0.02             # Small non-zero init gives immediate gradients without shocking Stage 1
    guidance_noise_scale: float = 0.10      # Paper Table 3 optimal guidance noise scale
    guidance_noise_max_scale: Optional[float] = None  # Optional multi-scale upper bound for extreme depth-noise robustness
    guidance_noise_heavy_prob: float = 0.25           # Fraction of batches using multi-scale heavy noise when max_scale is set
    state_jitter_std: float = 0.0           # Optional 3D EE state jitter during training for closed-loop drift recovery
    pointcloud_jitter_std: float = 0.003    # Mild 3mm pointcloud jitter during training for noise robustness
    relative_action: bool = True            # Predict delta around current pose for strong spatial generalization
    relative_guidance: bool = True          # Express guidance pose relative to current state S_t
    relative_pcd_z: bool = False            # Subtract min foreground z for table-height invariance (e.g. LIBERO)


def _cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Improved DDPM cosine noise schedule (squaredcos_cap_v2)."""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 1e-4, 0.999).float()


def _align_quaternions_to_ref(target: torch.Tensor, ref: torch.Tensor, dim: int) -> torch.Tensor:
    """Align antipodal quaternions in `target` to the hemisphere of `ref` (no-op if dim not in {8, 16})."""
    if dim not in (8, 16):
        return target
    out = target.clone()
    slices = (slice(3, 7),) if dim == 8 else (slice(3, 7), slice(11, 15))
    for sl in slices:
        q_t = out[..., sl]
        q_r = ref[..., sl]
        while q_r.ndim < q_t.ndim:
            q_r = q_r.unsqueeze(1)
        dot = torch.sum(q_t * q_r, dim=-1, keepdim=True)
        out[..., sl] = torch.where(dot < 0.0, -q_t, q_t)
    return out


class GAEDiffusionPolicy(nn.Module):
    """Generalizable Action Expert (GAE): Geometry-aware 1D Conditional Diffusion Policy."""

    def __init__(self, config: Optional[GAEPolicyConfig] = None):
        super().__init__()
        self.cfg = config or GAEPolicyConfig()
        if self.cfg.prediction_type not in ("sample", "v_prediction", "epsilon"):
            raise ValueError(f"Unsupported prediction_type: {self.cfg.prediction_type}")

        if self.cfg.pcd_encoder_type == "pointnet_v2":
            pcd_in_ch = 9 if self.cfg.action_dim != 16 else 15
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
        g_hidden = max(128, min(256, g_in_dim * 4))
        self.guidance_encoder = GuidancePoseEncoder(g_in_dim, hidden_dim=g_hidden, out_dim=self.cfg.guidance_embed_dim)

        global_cond_dim = (
            self.cfg.state_embed_dim + self.cfg.guidance_embed_dim + self.cfg.pcd_embed_dim
        )
        self.noise_pred_net = ConditionalUnet1D(
            action_dim=self.cfg.action_dim,
            global_cond_dim=global_cond_dim,
            diffusion_step_embed_dim=self.cfg.diffusion_step_embed_dim,
            down_dims=self.cfg.unet_down_dims,
        )

        # Register DDPM/DDIM schedule buffers
        betas = _cosine_beta_schedule(self.cfg.num_train_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

        # Action & state normalization statistics (updated via `set_normalizer`)
        self.register_buffer("act_mean", torch.zeros(self.cfg.action_dim))
        self.register_buffer("act_std", torch.ones(self.cfg.action_dim))
        self.register_buffer("state_mean", torch.zeros(self.cfg.state_dim))
        self.register_buffer("state_std", torch.ones(self.cfg.state_dim))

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
        """Convert absolute SE(3) action chunk into normalized target space."""
        if self.cfg.relative_action and state.shape[-1] == actions.shape[-1]:
            aligned = _align_quaternions_to_ref(actions, state, self.cfg.action_dim)
            delta = aligned - state.unsqueeze(1)
            # Keep gripper target absolute (last channel per arm)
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
        """Invert normalization & relative offset back to absolute SE(3) poses."""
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
        """Build pure-geometry uncolored point cloud descriptors (no RGB)."""
        if self.cfg.pcd_encoder_type == "pointnet_v1":
            ee_xyz = state[:, :3].unsqueeze(1)
            return (pointcloud - ee_xyz) * 4.0

        ee_xyz = state[:, :3].unsqueeze(1)               # (B, 1, 3)
        g_xyz = guidance_xyz.unsqueeze(1)                # (B, 1, 3)
        rel_ee = (pointcloud - ee_xyz) * 4.0             # (B, N, 3)
        dist_ee = torch.norm(rel_ee, dim=-1, keepdim=True)  # (B, N, 1)
        rel_g = (pointcloud - g_xyz) * 4.0               # (B, N, 3)
        dist_g = torch.norm(rel_g, dim=-1, keepdim=True) # (B, N, 1)
        if self.cfg.relative_pcd_z:
            z_min = pointcloud[:, :, 2:3].min(dim=1, keepdim=True).values
            z_feat = (pointcloud[:, :, 2:3] - z_min) * 2.0
        else:
            z_feat = pointcloud[:, :, 2:3] * 2.0         # (B, N, 1)

        if self.cfg.action_dim == 16 and state.shape[-1] >= 11:
            ee_r = state[:, 8:11].unsqueeze(1)
            rel_ee_r = (pointcloud - ee_r) * 4.0
            dist_ee_r = torch.norm(rel_ee_r, dim=-1, keepdim=True)
            if guidance_xyz_right is not None:
                rel_gr = (pointcloud - guidance_xyz_right.unsqueeze(1)) * 4.0
                dist_gr = torch.norm(rel_gr, dim=-1, keepdim=True)
            else:
                rel_gr = rel_ee_r
                dist_gr = dist_ee_r
            return torch.cat([rel_ee, dist_ee, rel_g, dist_g, z_feat, rel_ee_r, dist_ee_r, dist_gr, rel_gr[:, :, :1]], dim=-1)

        return torch.cat([rel_ee, dist_ee, rel_g, dist_g, z_feat], dim=-1)  # (B, N, 9)

    def encode_condition(
        self,
        state: torch.Tensor,
        guidance_pose: torch.Tensor,
        pointcloud: Optional[torch.Tensor] = None,
        mask_pointcloud: bool = False,
        apply_guidance_noise: bool = False,
        noise_scale_override: Optional[float] = None,
    ) -> torch.Tensor:
        """Build conditioning vector f_t^A = concat(f_t^s, f_t^g, f_t^{pc}) (Section 3.3)."""
        B = state.shape[0]
        device = state.device

        # Support single guidance pose (B, D) or multi-step guidance window (B, K, D)
        if guidance_pose.ndim == 2:
            g_seq = guidance_pose.unsqueeze(1)  # (B, 1, D)
        else:
            g_seq = guidance_pose               # (B, K, D)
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

        # Perturb normalized guidance pose during training (Section 3.3, Table 3 optimal = 0.10)
        scale = self.cfg.guidance_noise_scale if noise_scale_override is None else noise_scale_override
        g_xyz_for_pcd = g_seq[:, -1, :3]
        g_xyz_r_for_pcd = g_seq[:, -1, 8:11] if Dg == 16 else None
        if apply_guidance_noise and scale > 0.0:
            if (not mask_pointcloud) and self.cfg.guidance_noise_max_scale is not None and self.cfg.guidance_noise_max_scale > scale:
                # Multi-scale curriculum: 50% clean/Table-3 scale, 50% log-uniform up to max_scale
                # so PointNetV2 masters both high-precision (0-1 cm) and heavy depth noise (10-50 cm).
                log_lo = math.log(scale)
                log_hi = math.log(self.cfg.guidance_noise_max_scale)
                rand_scales = torch.exp(torch.empty((B, 1, 1), device=device, dtype=norm_guidance.dtype).uniform_(log_lo, log_hi))
                use_heavy = (torch.rand((B, 1, 1), device=device) < float(self.cfg.guidance_noise_heavy_prob))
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
            # Reflect the same xyz perturbation into PointNetV2 guidance reference so PointNet learns
            # to detect & correct mismatches between noisy guidance and real 3D geometry!
            if Dg >= 3:
                g_xyz_for_pcd = g_xyz_for_pcd + noise[:, -1, :3] * denom[:3]
            if Dg == 16:
                g_xyz_r_for_pcd = g_xyz_r_for_pcd + noise[:, -1, 8:11] * denom[8:11]

        enc_dtype = (
            self.state_encoder.net[0].weight.dtype
            if hasattr(self.state_encoder.net[0], "weight")
            else self.state_encoder.net[0].weight_scale.dtype
        )
        f_s = self.state_encoder(norm_state.to(enc_dtype))
        f_g = self.guidance_encoder(norm_guidance.reshape(B, K * Dg).to(enc_dtype))

        if mask_pointcloud or pointcloud is None:
            # APPF Stage 1: Action Pre-training masks out point cloud features
            f_pc = torch.zeros((B, self.cfg.pcd_embed_dim), device=device, dtype=f_s.dtype)
        else:
            pcd_in = pointcloud
            if self.training and self.cfg.pointcloud_jitter_std > 0.0:
                pcd_in = pcd_in + torch.randn_like(pcd_in) * self.cfg.pointcloud_jitter_std
            pcd_feats = self._build_pcd_features(pcd_in, state, g_xyz_for_pcd, g_xyz_r_for_pcd)
            f_pc = self.pcd_encoder(pcd_feats.to(enc_dtype))
            if self.pcd_gate is not None:
                f_pc = torch.tanh(self.pcd_gate).to(f_pc.dtype).unsqueeze(0) * f_pc

        return torch.cat([f_s, f_g, f_pc], dim=-1)

    def compute_loss(
        self,
        state: torch.Tensor,
        guidance_pose: torch.Tensor,
        actions: torch.Tensor,
        pointcloud: Optional[torch.Tensor] = None,
        mask_pointcloud: bool = False,
        guidance_noise_scale: Optional[float] = None,
    ) -> torch.Tensor:
        """DDPM denoising MSE loss supporting `sample` (a_0), `v_prediction`, and `epsilon`."""
        B = actions.shape[0]
        device = actions.device

        # Optional 3D EE proprioceptive jitter (closed-loop drift recovery when relative_action=True)
        state_in = state
        if self.training and self.cfg.state_jitter_std > 0.0 and self.cfg.relative_action:
            jitter = torch.zeros_like(state)
            jitter[:, :3] = torch.randn((B, 3), device=device, dtype=state.dtype) * self.cfg.state_jitter_std
            if self.cfg.action_dim == 16 and state.shape[-1] >= 11:
                jitter[:, 8:11] = torch.randn((B, 3), device=device, dtype=state.dtype) * self.cfg.state_jitter_std
            state_in = state + jitter

        a0 = self._to_policy_target(state_in, actions)
        k = torch.randint(0, self.cfg.num_train_timesteps, (B,), device=device, dtype=torch.long)
        eps = torch.randn_like(a0)

        sqrt_alpha_bar = self.sqrt_alphas_cumprod[k].view(B, 1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[k].view(B, 1, 1)
        ak = sqrt_alpha_bar * a0 + sqrt_one_minus * eps

        global_cond = self.encode_condition(
            state=state_in,
            guidance_pose=guidance_pose,
            pointcloud=pointcloud,
            mask_pointcloud=mask_pointcloud,
            apply_guidance_noise=True,
            noise_scale_override=guidance_noise_scale,
        )
        model_out = self.noise_pred_net(ak, k, global_cond)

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
    ) -> torch.Tensor:
        """Sample SE(3) action chunk (B, action_chunk, action_dim) via 10-step DDIM (Table 4)."""
        self.eval()
        B = state.shape[0]
        device = state.device
        steps = num_inference_steps or self.cfg.num_inference_steps

        # No guidance noise added at inference time (Section 3.3)
        global_cond = self.encode_condition(
            state=state,
            guidance_pose=guidance_pose,
            pointcloud=pointcloud,
            mask_pointcloud=mask_pointcloud,
            apply_guidance_noise=False,
        )

        # Diffusers-compatible "leading" DDIM timestep spacing: [T-step, ..., step, 0]
        step_ratio = max(self.cfg.num_train_timesteps // steps, 1)
        ts = (torch.arange(0, steps, device=device, dtype=torch.long) * step_ratio).flip(0)
        x = torch.randn(
            (B, self.cfg.action_chunk, self.cfg.action_dim),
            device=device,
            generator=generator,
        )

        for i, t_cur in enumerate(ts):
            t_batch = torch.full((B,), int(t_cur.item()), device=device, dtype=torch.long)
            model_out = self.noise_pred_net(x, t_batch, global_cond)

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
                if sigma > 0.0:
                    noise = torch.randn(x.shape, device=device, generator=generator)
                else:
                    noise = 0.0
                x = torch.sqrt(alpha_bar_prev) * pred_x0 + dir_xt + sigma * noise

        return self._from_policy_target(state, x)
