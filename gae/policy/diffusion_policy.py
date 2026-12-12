"""Generalizable Action Expert (GAE) Diffusion Policy (Section 3.3 & Appendix A).

Implements all paper specifications verbatim:
  - Conv-based 1D Conditional Diffusion Policy (DDPM 500 train steps / DDIM 10 inference steps).
  - Action space: SE(3) end-effector poses (8D single-arm or 16D dual-arm), chunk length = 8.
  - Conditioning C_A = {S_t, P_g, O_pcd}:
      f_t^A = concat(MLP(S_t), MLP(P_g), PointNet(O_pcd))
  - Guidance pose noise perturbation during training (Table 3 optimal: noise_scale = 0.10),
    encouraging reliance on point cloud geometry for obstacle avoidance & pose refinement.
  - APPF two-stage training support via `mask_pointcloud`:
      Stage 1 (Action Pre-training): mask_pointcloud=True  -> zero out f_t^{pc}
      Stage 2 (Pointcloud Fine-tuning): mask_pointcloud=False -> unmasked 512-pt O_pcd
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import GuidancePoseEncoder, PointNetEncoder, StateEncoder
from .unet1d import ConditionalUnet1D


@dataclass
class GAEPolicyConfig:
    """Configuration matching Table 4 (Appendix A) of GAE (ICML 2026)."""

    action_dim: int = 8                     # Single-arm: [x,y,z,qx,qy,qz,qw,grip] (16 for dual-arm)
    state_dim: int = 8                      # Proprioceptive state S_t
    guidance_dim: int = 8                   # Guidance pose P_g sampled from B-spline
    action_chunk: int = 8                   # Paper: action chunk = 8 (20 Hz -> 0.4s horizon)
    num_points: int = 512                   # Paper: 512 uncolored foreground points
    pcd_embed_dim: int = 128
    state_embed_dim: int = 64
    guidance_embed_dim: int = 64
    diffusion_step_embed_dim: int = 128
    unet_down_dims: tuple[int, ...] = (128, 256, 512)
    num_train_timesteps: int = 500          # Paper Table 4: 500 training denoising steps
    num_inference_steps: int = 10           # Paper Table 4: 10 DDIM inference steps
    guidance_noise_scale: float = 0.10      # Paper Table 3 optimal guidance noise scale
    relative_action: bool = True            # Predict delta around current pose for strong spatial generalization


def _cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Improved DDPM cosine noise schedule (squaredcos_cap_v2)."""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 1e-4, 0.999).float()


class GAEDiffusionPolicy(nn.Module):
    """Generalizable Action Expert (GAE): Geometry-aware 1D Conditional Diffusion Policy."""

    def __init__(self, config: Optional[GAEPolicyConfig] = None):
        super().__init__()
        self.cfg = config or GAEPolicyConfig()

        self.pcd_encoder = PointNetEncoder(in_channels=3, out_dim=self.cfg.pcd_embed_dim)
        self.state_encoder = StateEncoder(self.cfg.state_dim, out_dim=self.cfg.state_embed_dim)
        self.guidance_encoder = GuidancePoseEncoder(self.cfg.guidance_dim, out_dim=self.cfg.guidance_embed_dim)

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

        # Action normalization statistics (updated via `set_normalizer`)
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
            delta = actions - state.unsqueeze(1)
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
                # Re-normalize predicted quaternions onto unit S^3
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

    def encode_condition(
        self,
        state: torch.Tensor,
        guidance_pose: torch.Tensor,
        pointcloud: Optional[torch.Tensor] = None,
        mask_pointcloud: bool = False,
        apply_guidance_noise: bool = False,
        noise_scale_override: Optional[float] = None,
    ) -> torch.Tensor:
        """Build conditioning vector f_t^A = concat(f_t^s, f_t^g, f_t^{pc}) (Section 3.3).

        Point cloud coordinates are centered relative to current EE position for
        strong spatial translation invariance across workspaces and viewpoints.
        """
        B = state.shape[0]
        device = state.device

        # Express guidance pose relative to current proprioceptive state for translation equivariance
        g_pose = guidance_pose
        norm_state = (state - self.state_mean) / self.state_std
        if self.cfg.relative_action and g_pose.shape[-1] == state.shape[-1]:
            rel_guidance = g_pose - state
            if g_pose.shape[-1] == 8:
                rel_guidance[:, 7] = g_pose[:, 7]
            elif g_pose.shape[-1] == 16:
                rel_guidance[:, 7] = g_pose[:, 7]
                rel_guidance[:, 15] = g_pose[:, 15]
            norm_guidance = rel_guidance / torch.clamp(self.act_std, min=0.05)
        else:
            norm_guidance = (g_pose - self.state_mean) / self.state_std

        # Perturb normalized guidance pose during training (Section 3.3, Table 3 optimal = 0.10)
        scale = self.cfg.guidance_noise_scale if noise_scale_override is None else noise_scale_override
        if apply_guidance_noise and scale > 0.0:
            noise = torch.randn_like(norm_guidance) * scale
            if norm_guidance.shape[-1] == 8:
                noise[:, 7] = 0.0
            elif norm_guidance.shape[-1] == 16:
                noise[:, 7] = 0.0
                noise[:, 15] = 0.0
            norm_guidance = norm_guidance + noise

        f_s = self.state_encoder(norm_state)
        f_g = self.guidance_encoder(norm_guidance)

        if mask_pointcloud or pointcloud is None:
            # APPF Stage 1: Action Pre-training masks out point cloud features
            f_pc = torch.zeros((B, self.cfg.pcd_embed_dim), device=device, dtype=f_s.dtype)
        else:
            # Center uncolored point cloud at current EE xyz and scale to O(1) for PointNet
            ee_xyz = state[:, :3].unsqueeze(1)
            rel_pcd = (pointcloud - ee_xyz) * 4.0
            f_pc = self.pcd_encoder(rel_pcd)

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
        """DDPM denoising MSE loss L_AE = E[||eps - eps_theta(a_t^k, k, f_t^A)||^2] (Eq. 3)."""
        B = actions.shape[0]
        device = actions.device

        a0 = self._to_policy_target(state, actions)
        k = torch.randint(0, self.cfg.num_train_timesteps, (B,), device=device, dtype=torch.long)
        eps = torch.randn_like(a0)

        sqrt_alpha_bar = self.sqrt_alphas_cumprod[k].view(B, 1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[k].view(B, 1, 1)
        ak = sqrt_alpha_bar * a0 + sqrt_one_minus * eps

        global_cond = self.encode_condition(
            state=state,
            guidance_pose=guidance_pose,
            pointcloud=pointcloud,
            mask_pointcloud=mask_pointcloud,
            apply_guidance_noise=True,
            noise_scale_override=guidance_noise_scale,
        )
        eps_pred = self.noise_pred_net(ak, k, global_cond)
        return F.mse_loss(eps_pred, eps)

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
        # Avoids singularity at t = T-1 where sqrt(alpha_bar_t) -> 0 under cosine schedule.
        step_ratio = max(self.cfg.num_train_timesteps // steps, 1)
        ts = (torch.arange(0, steps, device=device, dtype=torch.long) * step_ratio).flip(0)
        x = torch.randn(
            (B, self.cfg.action_chunk, self.cfg.action_dim),
            device=device,
            generator=generator,
        )

        for i, t_cur in enumerate(ts):
            t_batch = torch.full((B,), int(t_cur.item()), device=device, dtype=torch.long)
            eps_pred = self.noise_pred_net(x, t_batch, global_cond)

            alpha_bar_t = self.alphas_cumprod[t_cur]
            alpha_bar_prev = self.alphas_cumprod[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=device)

            pred_x0 = (x - torch.sqrt(1.0 - alpha_bar_t) * eps_pred) / torch.sqrt(alpha_bar_t)
            pred_x0 = torch.clamp(pred_x0, -5.0, 5.0)

            sigma = eta * torch.sqrt(
                torch.clamp((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t) * (1.0 - alpha_bar_t / alpha_bar_prev), min=0.0)
            )
            dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev - sigma**2, min=0.0)) * eps_pred
            if sigma > 0.0 and i + 1 < len(ts):
                noise = torch.randn(x.shape, device=device, generator=generator)
            else:
                noise = 0.0
            x = torch.sqrt(alpha_bar_prev) * pred_x0 + dir_xt + sigma * noise

        return self._from_policy_target(state, x)
