"""Unified faithful reproductions of representative Pose-Guided Action Generation works.

Every model conforms to the same clean interface as `GAEDiffusionPolicy`:
  - `set_normalizer(act_mean, act_std, state_mean, state_std)`
  - `compute_loss(state, guidance_pose, actions, pointcloud=None, mask_pointcloud=False,
                  guidance_noise_scale=None, guidance_traj=None)`
  - `predict_action(state, guidance_pose, pointcloud=None, mask_pointcloud=False,
                    num_inference_steps=None, guidance_traj=None)`

Supports both:
  1. TabletopGAEEnv (action_dim=8 SE(3)+grip, state_dim=8, guidance_dim=8, relative_action=True)
  2. LIBERO MuJoCo (action_dim=7 OSC_POSE delta, state_dim=8, guidance_dim=8, relative_action=False)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from gae.policy.diffusion_policy import _cosine_beta_schedule
from gae.policy.encoders import GuidancePoseEncoder, PointNetEncoder, StateEncoder
from gae.policy.unet1d import ConditionalUnet1D, SinusoidalPosEmb


@dataclass
class SurveyPolicyConfig:
    """Shared hyperparameters for apples-to-apples reproduction across survey methods."""

    method: str = "gravmad"
    action_dim: int = 8
    state_dim: int = 8
    guidance_dim: int = 8
    action_chunk: int = 8
    num_points: int = 512
    pcd_embed_dim: int = 128
    state_embed_dim: int = 64
    guidance_embed_dim: int = 64
    diffusion_step_embed_dim: int = 128
    unet_down_dims: tuple[int, ...] = (128, 256, 512)
    num_train_timesteps: int = 500
    num_inference_steps: int = 10
    guidance_noise_scale: float = 0.10
    relative_action: bool = True
    # Method-specific knobs (defaults match paper descriptions)
    guidance_dropout_prob: float = 0.50     # HoMeR-Cond: 50% guidance masking
    saliency_sigma: float = 0.08            # GravMAD / HoMeR-Cond Gaussian bandwidth (m)
    disco_guidance_scale: float = 0.25      # DISCO / AffordDP sampling-time soft guidance weight
    disco_obstacle_repulse: float = 0.035   # DISCO obstacle clearance radius (m)
    oasis_pose_loss_weight: float = 0.50    # OASIS auxiliary SE(3) pose loss weight
    bikc_consistency_weight: float = 0.25   # BiKC+ consistency regularization weight
    chained_vel_reg_weight: float = 0.05    # ChainedDiffuser / HDP kinematic smoothness weight


class MultiScalePointNet(nn.Module):
    """PointNet supporting arbitrary per-point channels with dual max+mean geometric pooling."""

    def __init__(
        self,
        in_channels: int,
        hidden_dims: tuple[int, ...] = (64, 128, 256),
        out_dim: int = 128,
        use_mean_pool: bool = True,
    ):
        super().__init__()
        self.use_mean_pool = use_mean_pool
        layers: list[nn.Module] = []
        c_in = in_channels
        for h in hidden_dims:
            layers.extend([nn.Linear(c_in, h), nn.LayerNorm(h), nn.Mish()])
            c_in = h
        self.point_mlp = nn.Sequential(*layers)
        pool_dim = hidden_dims[-1] * (2 if use_mean_pool else 1)
        self.proj = nn.Sequential(
            nn.Linear(pool_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, pcd: torch.Tensor) -> torch.Tensor:
        feat = self.point_mlp(pcd)  # (B, N, H)
        f_max = torch.max(feat, dim=1).values
        if self.use_mean_pool:
            f_mean = torch.mean(feat, dim=1)
            pooled = torch.cat([f_max, f_mean], dim=-1)
        else:
            pooled = f_max
        return self.proj(pooled)


class BasePoseGuidedPolicy(nn.Module):
    """Common normalization, SE(3) delta transforms, DDPM/DDIM & Flow utilities."""

    def __init__(self, config: Optional[SurveyPolicyConfig] = None):
        super().__init__()
        self.cfg = config or SurveyPolicyConfig()

        betas = _cosine_beta_schedule(self.cfg.num_train_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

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
        if self.cfg.relative_action and state.shape[-1] == actions.shape[-1]:
            delta = actions - state.unsqueeze(1)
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

    def _normalize_state_and_guidance(
        self,
        state: torch.Tensor,
        guidance_pose: torch.Tensor,
        apply_guidance_noise: bool = False,
        noise_scale_override: Optional[float] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (norm_state, norm_guidance, noisy_guidance_xyz_world)."""
        norm_state = (state - self.state_mean) / self.state_std
        g_xyz = guidance_pose[:, :3]

        if guidance_pose.shape[-1] == state.shape[-1]:
            rel_guidance = guidance_pose - state
            if guidance_pose.shape[-1] == 8:
                rel_guidance[:, 7] = guidance_pose[:, 7]
            elif guidance_pose.shape[-1] == 16:
                rel_guidance[:, 7] = guidance_pose[:, 7]
                rel_guidance[:, 15] = guidance_pose[:, 15]
            if self.cfg.relative_action and self.cfg.action_dim == guidance_pose.shape[-1]:
                denom = torch.clamp(self.act_std, min=0.05)
            else:
                denom = torch.clamp(self.state_std, min=0.05)
            norm_guidance = rel_guidance / denom
        else:
            norm_guidance = guidance_pose

        scale = self.cfg.guidance_noise_scale if noise_scale_override is None else noise_scale_override
        if apply_guidance_noise and scale > 0.0:
            noise = torch.randn_like(norm_guidance) * scale
            if norm_guidance.shape[-1] == 8:
                noise[:, 7] = 0.0
            elif norm_guidance.shape[-1] == 16:
                noise[:, 7] = 0.0
                noise[:, 15] = 0.0
            norm_guidance = norm_guidance + noise
            # Keep 3D spatial features consistent with perturbed guidance pose
            xyz_noise_m = noise[:, :3] * (
                torch.clamp(self.act_std[:3], min=0.05)
                if (self.cfg.relative_action and self.cfg.action_dim == guidance_pose.shape[-1])
                else torch.clamp(self.state_std[:3], min=0.05)
            )
            g_xyz = g_xyz + xyz_noise_m

        return norm_state, norm_guidance, g_xyz

    def _get_guidance_traj(
        self,
        state: torch.Tensor,
        guidance_pose: torch.Tensor,
        guidance_traj: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return (B, H, D_g) lookahead guidance trajectory; linearly interpolates if only P_g is given."""
        if guidance_traj is not None:
            return guidance_traj
        B, D = guidance_pose.shape
        H = self.cfg.action_chunk
        alphas = torch.linspace(1.0 / H, 1.0, H, device=state.device, dtype=state.dtype).view(1, H, 1)
        if state.shape[-1] == D:
            traj = state.unsqueeze(1) * (1.0 - alphas) + guidance_pose.unsqueeze(1) * alphas
            if D == 8:
                traj[..., 7] = guidance_pose[:, 7:8]
            elif D == 16:
                traj[..., 7] = guidance_pose[:, 7:8]
                traj[..., 15] = guidance_pose[:, 15:16]
            return traj
        return guidance_pose.unsqueeze(1).expand(B, H, D)

    def _ddim_sample_from_net(
        self,
        net: nn.Module,
        state: torch.Tensor,
        global_cond: torch.Tensor,
        num_inference_steps: Optional[int] = None,
        eta: float = 0.0,
        generator: Optional[torch.Generator] = None,
        x0_hook=None,
    ) -> torch.Tensor:
        B = state.shape[0]
        device = state.device
        steps = num_inference_steps or self.cfg.num_inference_steps
        step_ratio = max(self.cfg.num_train_timesteps // steps, 1)
        ts = (torch.arange(0, steps, device=device, dtype=torch.long) * step_ratio).flip(0)
        x = torch.randn((B, self.cfg.action_chunk, self.cfg.action_dim), device=device, generator=generator)

        for i, t_cur in enumerate(ts):
            t_batch = torch.full((B,), int(t_cur.item()), device=device, dtype=torch.long)
            eps_pred = net(x, t_batch, global_cond)

            alpha_bar_t = self.alphas_cumprod[t_cur]
            alpha_bar_prev = self.alphas_cumprod[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=device)

            pred_x0 = (x - torch.sqrt(1.0 - alpha_bar_t) * eps_pred) / torch.sqrt(alpha_bar_t)
            pred_x0 = torch.clamp(pred_x0, -5.0, 5.0)
            if x0_hook is not None:
                pred_x0 = x0_hook(pred_x0, i, steps)
                # Re-derive consistent epsilon after guidance refinement
                eps_pred = (x - torch.sqrt(alpha_bar_t) * pred_x0) / torch.clamp(torch.sqrt(1.0 - alpha_bar_t), min=1e-5)

            sigma = eta * torch.sqrt(
                torch.clamp((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t) * (1.0 - alpha_bar_t / alpha_bar_prev), min=0.0)
            )
            dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev - sigma**2, min=0.0)) * eps_pred
            noise = torch.randn(x.shape, device=device, generator=generator) if (sigma > 0.0 and i + 1 < len(ts)) else 0.0
            x = torch.sqrt(alpha_bar_prev) * pred_x0 + dir_xt + sigma * noise

        return self._from_policy_target(state, x)


# =============================================================================
# 1. GravMAD (arXiv:2409.20154): 3D Spatial Cost Field + Gripper Field (GravMap)
# =============================================================================
class GravMADPolicy(BasePoseGuidedPolicy):
    """GravMAD: Converts sub-goal keypose into 3D GravMap (cost field m_c + gripper field m_o)."""

    def __init__(self, config: Optional[SurveyPolicyConfig] = None):
        super().__init__(config)
        # Per-point GravMap features (11 channels):
        #   rel_ee(3), rel_goal(3), dist_ee(1), dist_goal(1), cost_fine(1), cost_coarse(1), gripper_field(1)
        self.gravmap_encoder = MultiScalePointNet(in_channels=11, out_dim=self.cfg.pcd_embed_dim, use_mean_pool=True)
        self.state_encoder = StateEncoder(self.cfg.state_dim, out_dim=self.cfg.state_embed_dim)
        self.guidance_encoder = GuidancePoseEncoder(self.cfg.guidance_dim, out_dim=self.cfg.guidance_embed_dim)
        cond_dim = self.cfg.state_embed_dim + self.cfg.guidance_embed_dim + self.cfg.pcd_embed_dim
        self.noise_pred_net = ConditionalUnet1D(
            action_dim=self.cfg.action_dim,
            global_cond_dim=cond_dim,
            diffusion_step_embed_dim=self.cfg.diffusion_step_embed_dim,
            down_dims=self.cfg.unet_down_dims,
        )

    def _build_gravmap(
        self, pointcloud: torch.Tensor, ee_xyz: torch.Tensor, g_xyz: torch.Tensor, g_grip: torch.Tensor
    ) -> torch.Tensor:
        rel_ee = (pointcloud - ee_xyz.unsqueeze(1)) * 4.0
        rel_g = (pointcloud - g_xyz.unsqueeze(1)) * 4.0
        dist_ee = torch.norm(pointcloud - ee_xyz.unsqueeze(1), dim=-1, keepdim=True)
        dist_g = torch.norm(pointcloud - g_xyz.unsqueeze(1), dim=-1, keepdim=True)
        sig1 = self.cfg.saliency_sigma
        sig2 = sig1 * 2.5
        m_c_fine = torch.exp(-(dist_g**2) / (2.0 * sig1**2))
        m_c_coarse = torch.exp(-(dist_g**2) / (2.0 * sig2**2))
        m_o = g_grip.view(-1, 1, 1) * m_c_fine
        return torch.cat([rel_ee, rel_g, dist_ee * 2.0, dist_g * 2.0, m_c_fine, m_c_coarse, m_o], dim=-1)

    def encode_condition(
        self, state, guidance_pose, pointcloud=None, mask_pointcloud=False,
        apply_guidance_noise=False, noise_scale_override=None,
    ) -> torch.Tensor:
        B = state.shape[0]
        norm_state, norm_guidance, g_xyz = self._normalize_state_and_guidance(
            state, guidance_pose, apply_guidance_noise, noise_scale_override
        )
        f_s = self.state_encoder(norm_state)
        f_g = self.guidance_encoder(norm_guidance)
        if mask_pointcloud or pointcloud is None:
            f_pc = torch.zeros((B, self.cfg.pcd_embed_dim), device=state.device, dtype=f_s.dtype)
        else:
            g_grip = guidance_pose[:, 7] if guidance_pose.shape[-1] >= 8 else torch.zeros(B, device=state.device)
            gravmap = self._build_gravmap(pointcloud, state[:, :3], g_xyz, g_grip)
            f_pc = self.gravmap_encoder(gravmap)
        return torch.cat([f_s, f_g, f_pc], dim=-1)

    def compute_loss(
        self, state, guidance_pose, actions, pointcloud=None, mask_pointcloud=False,
        guidance_noise_scale=None, guidance_traj=None,
    ) -> torch.Tensor:
        B = actions.shape[0]
        a0 = self._to_policy_target(state, actions)
        k = torch.randint(0, self.cfg.num_train_timesteps, (B,), device=state.device, dtype=torch.long)
        eps = torch.randn_like(a0)
        ak = self.sqrt_alphas_cumprod[k].view(B, 1, 1) * a0 + self.sqrt_one_minus_alphas_cumprod[k].view(B, 1, 1) * eps
        cond = self.encode_condition(state, guidance_pose, pointcloud, mask_pointcloud, True, guidance_noise_scale)
        return F.mse_loss(self.noise_pred_net(ak, k, cond), eps)

    @torch.no_grad()
    def predict_action(
        self, state, guidance_pose, pointcloud=None, mask_pointcloud=False,
        num_inference_steps=None, eta=0.0, generator=None, guidance_traj=None,
    ) -> torch.Tensor:
        self.eval()
        cond = self.encode_condition(state, guidance_pose, pointcloud, mask_pointcloud, False)
        return self._ddim_sample_from_net(self.noise_pred_net, state, cond, num_inference_steps, eta, generator)


# =============================================================================
# 2. 3D HAMSTER (IROS 2026, arXiv:2606.31329): 3D Path-in-PCD + Rectified Flow
# =============================================================================
class HAMSTER3DPolicy(BasePoseGuidedPolicy):
    """3D HAMSTER: Appends 3D path waypoints into scene point cloud + Rectified Flow Matching."""

    def __init__(self, config: Optional[SurveyPolicyConfig] = None):
        super().__init__(config)
        # Unified point cloud channels: [rel_ee_xyz(3), is_path(1), phase(1), grip(1), dist_to_ee(1)] = 7
        self.pcd_encoder = MultiScalePointNet(in_channels=7, out_dim=self.cfg.pcd_embed_dim, use_mean_pool=True)
        self.state_encoder = StateEncoder(self.cfg.state_dim, out_dim=self.cfg.state_embed_dim)
        self.guidance_encoder = GuidancePoseEncoder(self.cfg.guidance_dim, out_dim=self.cfg.guidance_embed_dim)
        cond_dim = self.cfg.state_embed_dim + self.cfg.guidance_embed_dim + self.cfg.pcd_embed_dim
        self.velocity_net = ConditionalUnet1D(
            action_dim=self.cfg.action_dim,
            global_cond_dim=cond_dim,
            diffusion_step_embed_dim=self.cfg.diffusion_step_embed_dim,
            down_dims=self.cfg.unet_down_dims,
        )

    def encode_condition(
        self, state, guidance_pose, pointcloud=None, mask_pointcloud=False,
        apply_guidance_noise=False, noise_scale_override=None, guidance_traj=None,
    ) -> torch.Tensor:
        B = state.shape[0]
        device = state.device
        norm_state, norm_guidance, g_xyz = self._normalize_state_and_guidance(
            state, guidance_pose, apply_guidance_noise, noise_scale_override
        )
        f_s = self.state_encoder(norm_state)
        f_g = self.guidance_encoder(norm_guidance)

        if mask_pointcloud or pointcloud is None:
            f_pc = torch.zeros((B, self.cfg.pcd_embed_dim), device=device, dtype=f_s.dtype)
        else:
            ee_xyz = state[:, :3].unsqueeze(1)
            # Scene points: is_path = 0
            N = pointcloud.shape[1]
            rel_scene = (pointcloud - ee_xyz) * 4.0
            d_scene = torch.norm(pointcloud - ee_xyz, dim=-1, keepdim=True) * 2.0
            scene_feat = torch.cat(
                [rel_scene, torch.zeros((B, N, 3), device=device, dtype=f_s.dtype), d_scene], dim=-1
            )
            # 3D path waypoints projected into same 3D space: is_path = 1
            traj = self._get_guidance_traj(state, guidance_pose, guidance_traj)  # (B, K, D_g)
            K = traj.shape[1]
            # Apply the same guidance xyz shift if perturbed
            shift = (g_xyz - guidance_pose[:, :3]).unsqueeze(1)
            path_xyz = traj[:, :, :3] + shift
            rel_path = (path_xyz - ee_xyz) * 4.0
            d_path = torch.norm(path_xyz - ee_xyz, dim=-1, keepdim=True) * 2.0
            phase = torch.linspace(0.1, 1.0, K, device=device, dtype=f_s.dtype).view(1, K, 1).expand(B, K, 1)
            is_path = torch.ones((B, K, 1), device=device, dtype=f_s.dtype)
            grip = traj[:, :, 7:8] if traj.shape[-1] >= 8 else torch.zeros((B, K, 1), device=device, dtype=f_s.dtype)
            path_feat = torch.cat([rel_path, is_path, phase, grip, d_path], dim=-1)

            combined = torch.cat([scene_feat, path_feat], dim=1)  # (B, N+K, 7)
            f_pc = self.pcd_encoder(combined)

        return torch.cat([f_s, f_g, f_pc], dim=-1)

    def compute_loss(
        self, state, guidance_pose, actions, pointcloud=None, mask_pointcloud=False,
        guidance_noise_scale=None, guidance_traj=None,
    ) -> torch.Tensor:
        """Rectified Flow Matching loss: x_t = (1 - t) z + t x_1, predict v = x_1 - z."""
        B = actions.shape[0]
        x1 = self._to_policy_target(state, actions)
        z = torch.randn_like(x1)
        t = torch.rand((B,), device=state.device, dtype=x1.dtype)
        xt = (1.0 - t.view(B, 1, 1)) * z + t.view(B, 1, 1) * x1
        v_target = x1 - z

        cond = self.encode_condition(
            state, guidance_pose, pointcloud, mask_pointcloud, True, guidance_noise_scale, guidance_traj
        )
        # Scale continuous t in [0, 1] to [0, 500] for sinusoidal embedding
        v_pred = self.velocity_net(xt, t * float(self.cfg.num_train_timesteps), cond)
        return F.mse_loss(v_pred, v_target)

    @torch.no_grad()
    def predict_action(
        self, state, guidance_pose, pointcloud=None, mask_pointcloud=False,
        num_inference_steps=None, eta=0.0, generator=None, guidance_traj=None,
    ) -> torch.Tensor:
        """Straight-line Euler ODE integration from t=0 -> t=1 (default 10 steps)."""
        self.eval()
        B = state.shape[0]
        device = state.device
        steps = num_inference_steps or self.cfg.num_inference_steps
        cond = self.encode_condition(state, guidance_pose, pointcloud, mask_pointcloud, False, guidance_traj=guidance_traj)

        x = torch.randn((B, self.cfg.action_chunk, self.cfg.action_dim), device=device, generator=generator)
        dt = 1.0 / float(steps)
        for i in range(steps):
            t_val = torch.full((B,), (i / float(steps)) * float(self.cfg.num_train_timesteps), device=device)
            v = self.velocity_net(x, t_val, cond)
            x = x + dt * v
        return self._from_policy_target(state, x)


# =============================================================================
# 3. OASIS (arXiv:2605.25829): SE(3) Pose-Supervised Hidden States + Action Decoder
# =============================================================================
class OASISPolicy(BasePoseGuidedPolicy):
    """OASIS: Predicts SE(3) trajectory with explicit pose supervision; conditions Transformer Flow Decoder."""

    def __init__(self, config: Optional[SurveyPolicyConfig] = None):
        super().__init__(config)
        d_model = 192
        self.d_model = d_model
        self.pcd_encoder = MultiScalePointNet(in_channels=6, out_dim=self.cfg.pcd_embed_dim, use_mean_pool=True)
        self.state_encoder = StateEncoder(self.cfg.state_dim, out_dim=self.cfg.state_embed_dim)
        self.guidance_encoder = GuidancePoseEncoder(self.cfg.guidance_dim, out_dim=self.cfg.guidance_embed_dim)
        cond_dim = self.cfg.state_embed_dim + self.cfg.guidance_embed_dim + self.cfg.pcd_embed_dim

        # Pose Trajectory Predictor producing pose-supervised hidden states H_pose: (B, H, d_model)
        self.pose_queries = nn.Parameter(torch.randn(1, self.cfg.action_chunk, d_model) * 0.02)
        self.cond_to_mem = nn.Sequential(nn.Linear(cond_dim, d_model), nn.LayerNorm(d_model), nn.Mish())
        pose_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=0.0, activation="gelu", batch_first=True
        )
        self.pose_transformer = nn.TransformerDecoder(pose_layer, num_layers=2)
        self.pose_head = nn.Linear(d_model, self.cfg.action_dim)

        # Downstream Action Decoder (Rectified Flow Transformer) conditioned on pose-supervised hidden states
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(d_model), nn.Linear(d_model, d_model), nn.Mish(), nn.Linear(d_model, d_model)
        )
        self.action_in = nn.Linear(self.cfg.action_dim, d_model)
        self.act_pos_emb = nn.Parameter(torch.randn(1, self.cfg.action_chunk, d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=0.0, activation="gelu", batch_first=True
        )
        self.action_decoder = nn.TransformerDecoder(dec_layer, num_layers=3)
        self.action_out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.cfg.action_dim))

    def _encode_pose_hidden(
        self, state, guidance_pose, pointcloud=None, mask_pointcloud=False,
        apply_guidance_noise=False, noise_scale_override=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = state.shape[0]
        norm_state, norm_guidance, g_xyz = self._normalize_state_and_guidance(
            state, guidance_pose, apply_guidance_noise, noise_scale_override
        )
        f_s = self.state_encoder(norm_state)
        f_g = self.guidance_encoder(norm_guidance)
        if mask_pointcloud or pointcloud is None:
            f_pc = torch.zeros((B, self.cfg.pcd_embed_dim), device=state.device, dtype=f_s.dtype)
        else:
            rel_ee = (pointcloud - state[:, :3].unsqueeze(1)) * 4.0
            rel_g = (pointcloud - g_xyz.unsqueeze(1)) * 4.0
            f_pc = self.pcd_encoder(torch.cat([rel_ee, rel_g], dim=-1))
        cond = torch.cat([f_s, f_g, f_pc], dim=-1)
        mem = self.cond_to_mem(cond).unsqueeze(1)  # (B, 1, D)
        q = self.pose_queries.expand(B, -1, -1)
        h_pose = self.pose_transformer(q, mem)     # (B, H, D) pose-supervised hidden states
        pred_pose_chunk = self.pose_head(h_pose)   # (B, H, A) explicit SE(3) target supervision
        return h_pose, pred_pose_chunk

    def _decode_velocity(self, xt: torch.Tensor, t_scaled: torch.Tensor, h_pose: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_emb(t_scaled).unsqueeze(1)
        q = self.action_in(xt) + self.act_pos_emb + t_emb
        out = self.action_decoder(q, h_pose)
        return self.action_out(out)

    def compute_loss(
        self, state, guidance_pose, actions, pointcloud=None, mask_pointcloud=False,
        guidance_noise_scale=None, guidance_traj=None,
    ) -> torch.Tensor:
        B = actions.shape[0]
        x1 = self._to_policy_target(state, actions)
        h_pose, pred_pose = self._encode_pose_hidden(
            state, guidance_pose, pointcloud, mask_pointcloud, True, guidance_noise_scale
        )
        # Explicit SE(3) pose trajectory supervision on hidden states
        loss_pose = F.mse_loss(pred_pose, x1)

        # Flow matching action decoder conditioned on pose-supervised hidden states
        z = torch.randn_like(x1)
        t = torch.rand((B,), device=state.device, dtype=x1.dtype)
        xt = (1.0 - t.view(B, 1, 1)) * z + t.view(B, 1, 1) * x1
        v_pred = self._decode_velocity(xt, t * float(self.cfg.num_train_timesteps), h_pose)
        loss_flow = F.mse_loss(v_pred, x1 - z)
        return loss_flow + self.cfg.oasis_pose_loss_weight * loss_pose

    @torch.no_grad()
    def predict_action(
        self, state, guidance_pose, pointcloud=None, mask_pointcloud=False,
        num_inference_steps=None, eta=0.0, generator=None, guidance_traj=None,
    ) -> torch.Tensor:
        self.eval()
        B = state.shape[0]
        device = state.device
        steps = num_inference_steps or self.cfg.num_inference_steps
        h_pose, _ = self._encode_pose_hidden(state, guidance_pose, pointcloud, mask_pointcloud, False)
        x = torch.randn((B, self.cfg.action_chunk, self.cfg.action_dim), device=device, generator=generator)
        dt = 1.0 / float(steps)
        for i in range(steps):
            t_val = torch.full((B,), (i / float(steps)) * float(self.cfg.num_train_timesteps), device=device)
            x = x + dt * self._decode_velocity(x, t_val, h_pose)
        return self._from_policy_target(state, x)


# =============================================================================
# 4. DISCO + AffordDP (arXiv:2406.09767 / 2412.03142): Constrained Inpainting / Soft Guidance
# =============================================================================
class DISCOPolicy(BasePoseGuidedPolicy):
    """DISCO / AffordDP: Diffusion Policy + sampling-time constrained inpainting & obstacle-aware soft guidance."""

    def __init__(self, config: Optional[SurveyPolicyConfig] = None):
        super().__init__(config)
        self.pcd_encoder = PointNetEncoder(in_channels=3, out_dim=self.cfg.pcd_embed_dim)
        self.state_encoder = StateEncoder(self.cfg.state_dim, out_dim=self.cfg.state_embed_dim)
        self.guidance_encoder = GuidancePoseEncoder(self.cfg.guidance_dim, out_dim=self.cfg.guidance_embed_dim)
        cond_dim = self.cfg.state_embed_dim + self.cfg.guidance_embed_dim + self.cfg.pcd_embed_dim
        self.noise_pred_net = ConditionalUnet1D(
            action_dim=self.cfg.action_dim,
            global_cond_dim=cond_dim,
            diffusion_step_embed_dim=self.cfg.diffusion_step_embed_dim,
            down_dims=self.cfg.unet_down_dims,
        )

    def encode_condition(
        self, state, guidance_pose, pointcloud=None, mask_pointcloud=False,
        apply_guidance_noise=False, noise_scale_override=None,
    ) -> torch.Tensor:
        B = state.shape[0]
        norm_state, norm_guidance, _ = self._normalize_state_and_guidance(
            state, guidance_pose, apply_guidance_noise, noise_scale_override
        )
        f_s = self.state_encoder(norm_state)
        f_g = self.guidance_encoder(norm_guidance)
        if mask_pointcloud or pointcloud is None:
            f_pc = torch.zeros((B, self.cfg.pcd_embed_dim), device=state.device, dtype=f_s.dtype)
        else:
            rel_pcd = (pointcloud - state[:, :3].unsqueeze(1)) * 4.0
            f_pc = self.pcd_encoder(rel_pcd)
        return torch.cat([f_s, f_g, f_pc], dim=-1)

    def compute_loss(
        self, state, guidance_pose, actions, pointcloud=None, mask_pointcloud=False,
        guidance_noise_scale=None, guidance_traj=None,
    ) -> torch.Tensor:
        B = actions.shape[0]
        a0 = self._to_policy_target(state, actions)
        k = torch.randint(0, self.cfg.num_train_timesteps, (B,), device=state.device, dtype=torch.long)
        eps = torch.randn_like(a0)
        ak = self.sqrt_alphas_cumprod[k].view(B, 1, 1) * a0 + self.sqrt_one_minus_alphas_cumprod[k].view(B, 1, 1) * eps
        cond = self.encode_condition(state, guidance_pose, pointcloud, mask_pointcloud, True, guidance_noise_scale)
        return F.mse_loss(self.noise_pred_net(ak, k, cond), eps)

    @torch.no_grad()
    def predict_action(
        self, state, guidance_pose, pointcloud=None, mask_pointcloud=False,
        num_inference_steps=None, eta=0.0, generator=None, guidance_traj=None,
    ) -> torch.Tensor:
        self.eval()
        cond = self.encode_condition(state, guidance_pose, pointcloud, mask_pointcloud, False)

        # Sampling-time Constrained Inpainting + Adaptive Affordance Guidance (DISCO / AffordDP)
        def _guided_x0_hook(pred_x0: torch.Tensor, step_idx: int, total_steps: int) -> torch.Tensor:
            progress = (step_idx + 1) / float(max(total_steps, 1))
            if progress < 0.3:
                return pred_x0

            if not (self.cfg.relative_action and self.cfg.action_dim == state.shape[-1]):
                # Delta OSC_POSE mode (e.g., LIBERO 7D): soft directional pull toward guidance pose
                if self.cfg.action_dim >= 3 and guidance_pose.shape[-1] >= 3:
                    raw = self._from_policy_target(state, pred_x0).clone()  # (B, H, 7)
                    delta_vec = guidance_pose[:, :3] - state[:, :3]
                    dist = torch.norm(delta_vec, dim=-1, keepdim=True)
                    desired_dir = delta_vec / torch.clamp(dist, min=0.05)
                    # Adaptive AffordDP weight: gentle pull when near target, suppressed on large outliers
                    trust = torch.exp(-(dist / 0.25) ** 2)
                    w = 0.15 * self.cfg.disco_guidance_scale * (1.0 - 0.5 * progress) * trust
                    raw[:, :, :3] = raw[:, :, :3] + w.unsqueeze(1) * (desired_dir.unsqueeze(1) - raw[:, :, :3])
                    return torch.clamp(self._to_policy_target(state, raw), -5.0, 5.0)
                return pred_x0

            abs_pred = self._from_policy_target(state, pred_x0)  # (B, H, 8)
            pos = abs_pred[:, :, :3].clone()

            # 1) Soft endpoint pull toward VLM guidance pose (adaptive: shrinks if guidance is far/outlier)
            g_pos = guidance_pose[:, :3]
            end_err = g_pos - pos[:, -1, :]
            err_norm = torch.norm(end_err, dim=-1, keepdim=True)
            # Adaptive weight (AffordDP): strong near target (<12cm), suppressed for gross VLM outliers (>20cm)
            trust = torch.exp(-(err_norm / 0.16) ** 2)
            w = self.cfg.disco_guidance_scale * (1.0 - 0.5 * progress) * trust
            ramp = torch.linspace(0.15, 1.0, self.cfg.action_chunk, device=state.device).view(1, -1, 1)
            pos = pos + (w.unsqueeze(1) * ramp) * end_err.unsqueeze(1)

            # 2) Obstacle-clearance soft repulsion against foreground obstacle points (z > 0.08m)
            if pointcloud is not None and not mask_pointcloud:
                # Focus repulsion on elevated obstacle points (above tabletop object/goal surface)
                elevated = pointcloud[:, :, 2] > 0.08
                r_safe = self.cfg.disco_obstacle_repulse
                # diff: (B, H, N, 3)
                diff = pos.unsqueeze(2) - pointcloud.unsqueeze(1)
                dist = torch.norm(diff, dim=-1)  # (B, H, N)
                mask = (dist < r_safe) & elevated.unsqueeze(1)
                if mask.any():
                    push_dir = diff / torch.clamp(dist.unsqueeze(-1), min=1e-4)
                    pen = torch.clamp(r_safe - dist, min=0.0) * mask.float()
                    # Prefer upward + lateral clearance
                    push = (push_dir * pen.unsqueeze(-1)).sum(dim=2) / torch.clamp(mask.float().sum(dim=2, keepdim=True), min=1.0)
                    push[:, :, 2] = torch.clamp(push[:, :, 2], min=0.0) + 0.35 * torch.norm(push[:, :, :2], dim=-1)
                    pos = pos + 0.5 * push

            abs_pred[:, :, :3] = pos
            return torch.clamp(self._to_policy_target(state, abs_pred), -5.0, 5.0)

        return self._ddim_sample_from_net(
            self.noise_pred_net, state, cond, num_inference_steps, eta, generator, x0_hook=_guided_x0_hook
        )


# =============================================================================
# 5. VLM-TDP (arXiv:2507.04524): Full Trajectory-Conditioned Diffusion Policy
# =============================================================================
class VLMTDPPolicy(BasePoseGuidedPolicy):
    """VLM-TDP: Conditions Diffusion Policy on full lookahead 3D VLM trajectory segment."""

    def __init__(self, config: Optional[SurveyPolicyConfig] = None):
        super().__init__(config)
        self.pcd_encoder = PointNetEncoder(in_channels=3, out_dim=self.cfg.pcd_embed_dim)
        self.state_encoder = StateEncoder(self.cfg.state_dim, out_dim=self.cfg.state_embed_dim)
        # 1D Temporal Trajectory Encoder over (B, H, guidance_dim)
        self.traj_conv = nn.Sequential(
            nn.Conv1d(self.cfg.guidance_dim, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.Mish(),
            nn.Conv1d(64, self.cfg.guidance_embed_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, self.cfg.guidance_embed_dim),
            nn.Mish(),
        )
        self.traj_proj = nn.Sequential(
            nn.Linear(self.cfg.guidance_embed_dim * 2, self.cfg.guidance_embed_dim),
            nn.LayerNorm(self.cfg.guidance_embed_dim),
        )
        cond_dim = self.cfg.state_embed_dim + self.cfg.guidance_embed_dim + self.cfg.pcd_embed_dim
        self.noise_pred_net = ConditionalUnet1D(
            action_dim=self.cfg.action_dim,
            global_cond_dim=cond_dim,
            diffusion_step_embed_dim=self.cfg.diffusion_step_embed_dim,
            down_dims=self.cfg.unet_down_dims,
        )

    def encode_condition(
        self, state, guidance_pose, pointcloud=None, mask_pointcloud=False,
        apply_guidance_noise=False, noise_scale_override=None, guidance_traj=None,
    ) -> torch.Tensor:
        B = state.shape[0]
        norm_state, _, _ = self._normalize_state_and_guidance(state, guidance_pose, False)
        traj = self._get_guidance_traj(state, guidance_pose, guidance_traj)  # (B, H, D_g)

        if traj.shape[-1] == state.shape[-1]:
            rel_traj = traj - state.unsqueeze(1)
            if traj.shape[-1] == 8:
                rel_traj[..., 7] = traj[..., 7]
            elif traj.shape[-1] == 16:
                rel_traj[..., 7] = traj[..., 7]
                rel_traj[..., 15] = traj[..., 15]
            denom = torch.clamp(
                self.act_std if (self.cfg.relative_action and self.cfg.action_dim == traj.shape[-1]) else self.state_std,
                min=0.05,
            )
            norm_traj = rel_traj / denom
        else:
            norm_traj = traj

        scale = self.cfg.guidance_noise_scale if noise_scale_override is None else noise_scale_override
        if apply_guidance_noise and scale > 0.0:
            # Correlated trajectory bias + per-step jitter (realistic VLM trajectory noise)
            bias = torch.randn((B, 1, norm_traj.shape[-1]), device=state.device) * scale
            jitter = torch.randn_like(norm_traj) * (0.25 * scale)
            noise = bias + jitter
            if norm_traj.shape[-1] == 8:
                noise[..., 7] = 0.0
            norm_traj = norm_traj + noise

        h_traj = self.traj_conv(norm_traj.transpose(1, 2))  # (B, C, H)
        f_g = self.traj_proj(torch.cat([h_traj.mean(dim=-1), h_traj[:, :, -1]], dim=-1))
        f_s = self.state_encoder(norm_state)

        if mask_pointcloud or pointcloud is None:
            f_pc = torch.zeros((B, self.cfg.pcd_embed_dim), device=state.device, dtype=f_s.dtype)
        else:
            rel_pcd = (pointcloud - state[:, :3].unsqueeze(1)) * 4.0
            f_pc = self.pcd_encoder(rel_pcd)
        return torch.cat([f_s, f_g, f_pc], dim=-1)

    def compute_loss(
        self, state, guidance_pose, actions, pointcloud=None, mask_pointcloud=False,
        guidance_noise_scale=None, guidance_traj=None,
    ) -> torch.Tensor:
        B = actions.shape[0]
        a0 = self._to_policy_target(state, actions)
        k = torch.randint(0, self.cfg.num_train_timesteps, (B,), device=state.device, dtype=torch.long)
        eps = torch.randn_like(a0)
        ak = self.sqrt_alphas_cumprod[k].view(B, 1, 1) * a0 + self.sqrt_one_minus_alphas_cumprod[k].view(B, 1, 1) * eps
        cond = self.encode_condition(
            state, guidance_pose, pointcloud, mask_pointcloud, True, guidance_noise_scale, guidance_traj
        )
        return F.mse_loss(self.noise_pred_net(ak, k, cond), eps)

    @torch.no_grad()
    def predict_action(
        self, state, guidance_pose, pointcloud=None, mask_pointcloud=False,
        num_inference_steps=None, eta=0.0, generator=None, guidance_traj=None,
    ) -> torch.Tensor:
        self.eval()
        cond = self.encode_condition(state, guidance_pose, pointcloud, mask_pointcloud, False, guidance_traj=guidance_traj)
        return self._ddim_sample_from_net(self.noise_pred_net, state, cond, num_inference_steps, eta, generator)


# =============================================================================
# 6. PoseInsert (arXiv:2505.09424): Pose-Guided Zero-Init Residual Gated Fusion
# =============================================================================
class PoseInsertPolicy(BasePoseGuidedPolicy):
    """PoseInsert: Pose-tracking backbone + zero-initialized adaptive gated pointcloud residual fusion."""

    def __init__(self, config: Optional[SurveyPolicyConfig] = None):
        super().__init__(config)
        fused_dim = self.cfg.state_embed_dim + self.cfg.guidance_embed_dim + self.cfg.pcd_embed_dim
        self.pcd_encoder = MultiScalePointNet(in_channels=6, out_dim=fused_dim, use_mean_pool=True)
        self.state_encoder = StateEncoder(self.cfg.state_dim, out_dim=self.cfg.state_embed_dim)
        self.guidance_encoder = GuidancePoseEncoder(self.cfg.guidance_dim, out_dim=self.cfg.guidance_embed_dim)

        # Pose-tracking backbone projection
        self.pose_backbone = nn.Sequential(
            nn.Linear(self.cfg.state_embed_dim + self.cfg.guidance_embed_dim, fused_dim),
            nn.LayerNorm(fused_dim),
            nn.Mish(),
            nn.Linear(fused_dim, fused_dim),
            nn.LayerNorm(fused_dim),
        )
        # Adaptive residual gate + zero-initialized global scale alpha (eliminates Stage 2 forgetting!)
        self.gate_net = nn.Sequential(
            nn.Linear(fused_dim * 2, fused_dim),
            nn.Mish(),
            nn.Linear(fused_dim, fused_dim),
            nn.Sigmoid(),
        )
        self.alpha_pc = nn.Parameter(torch.zeros(1))

        self.noise_pred_net = ConditionalUnet1D(
            action_dim=self.cfg.action_dim,
            global_cond_dim=fused_dim,
            diffusion_step_embed_dim=self.cfg.diffusion_step_embed_dim,
            down_dims=self.cfg.unet_down_dims,
        )

    def encode_condition(
        self, state, guidance_pose, pointcloud=None, mask_pointcloud=False,
        apply_guidance_noise=False, noise_scale_override=None,
    ) -> torch.Tensor:
        norm_state, norm_guidance, g_xyz = self._normalize_state_and_guidance(
            state, guidance_pose, apply_guidance_noise, noise_scale_override
        )
        f_s = self.state_encoder(norm_state)
        f_g = self.guidance_encoder(norm_guidance)
        h_pose = self.pose_backbone(torch.cat([f_s, f_g], dim=-1))

        if mask_pointcloud or pointcloud is None:
            return h_pose

        rel_ee = (pointcloud - state[:, :3].unsqueeze(1)) * 4.0
        rel_g = (pointcloud - g_xyz.unsqueeze(1)) * 4.0
        f_pc = self.pcd_encoder(torch.cat([rel_ee, rel_g], dim=-1))
        gate = self.gate_net(torch.cat([h_pose, f_pc], dim=-1))
        return h_pose + torch.tanh(self.alpha_pc) * gate * f_pc

    def compute_loss(
        self, state, guidance_pose, actions, pointcloud=None, mask_pointcloud=False,
        guidance_noise_scale=None, guidance_traj=None,
    ) -> torch.Tensor:
        B = actions.shape[0]
        a0 = self._to_policy_target(state, actions)
        k = torch.randint(0, self.cfg.num_train_timesteps, (B,), device=state.device, dtype=torch.long)
        eps = torch.randn_like(a0)
        ak = self.sqrt_alphas_cumprod[k].view(B, 1, 1) * a0 + self.sqrt_one_minus_alphas_cumprod[k].view(B, 1, 1) * eps
        cond = self.encode_condition(state, guidance_pose, pointcloud, mask_pointcloud, True, guidance_noise_scale)
        return F.mse_loss(self.noise_pred_net(ak, k, cond), eps)

    @torch.no_grad()
    def predict_action(
        self, state, guidance_pose, pointcloud=None, mask_pointcloud=False,
        num_inference_steps=None, eta=0.0, generator=None, guidance_traj=None,
    ) -> torch.Tensor:
        self.eval()
        cond = self.encode_condition(state, guidance_pose, pointcloud, mask_pointcloud, False)
        return self._ddim_sample_from_net(self.noise_pred_net, state, cond, num_inference_steps, eta, generator)


# =============================================================================
# 7. BiKC+ (arXiv:2601.12116): Keypose-Conditioned Consistency / Fast 2-step x0 Policy
# =============================================================================
class BiKCPlusPolicy(BasePoseGuidedPolicy):
    """BiKC+: Direct x0-prediction EDM/Consistency Policy with sub-phase completion conditioning (2-step fast sampling)."""

    def __init__(self, config: Optional[SurveyPolicyConfig] = None):
        super().__init__(config)
        self.pcd_encoder = MultiScalePointNet(in_channels=6, out_dim=self.cfg.pcd_embed_dim, use_mean_pool=True)
        self.state_encoder = StateEncoder(self.cfg.state_dim, out_dim=self.cfg.state_embed_dim)
        # Guidance encoder also receives scalar sub-phase completion distance ||g_xyz - ee_xyz||
        self.guidance_encoder = GuidancePoseEncoder(self.cfg.guidance_dim + 1, out_dim=self.cfg.guidance_embed_dim)
        cond_dim = self.cfg.state_embed_dim + self.cfg.guidance_embed_dim + self.cfg.pcd_embed_dim
        self.x0_net = ConditionalUnet1D(
            action_dim=self.cfg.action_dim,
            global_cond_dim=cond_dim,
            diffusion_step_embed_dim=self.cfg.diffusion_step_embed_dim,
            down_dims=self.cfg.unet_down_dims,
        )
        self.sigma_min = 0.002
        self.sigma_max = 1.5
        self.sigma_data = 0.8

    def _preconditioned_x0(self, x: torch.Tensor, sigma: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """EDM / Consistency Model boundary-condition preconditioning: f(x, sigma_min) = x."""
        s = sigma.view(-1, 1, 1)
        sd2 = self.sigma_data ** 2
        c_skip = sd2 / ((s - self.sigma_min) ** 2 + sd2)
        c_out = (self.sigma_data * (s - self.sigma_min)) / torch.sqrt(s**2 + sd2)
        c_in = 1.0 / torch.sqrt(s**2 + sd2)
        t_emb = torch.log(torch.clamp(sigma, min=1e-4)) * 100.0
        f_out = self.x0_net(c_in * x, t_emb, cond)
        return c_skip * x + c_out * f_out

    def encode_condition(
        self, state, guidance_pose, pointcloud=None, mask_pointcloud=False,
        apply_guidance_noise=False, noise_scale_override=None,
    ) -> torch.Tensor:
        B = state.shape[0]
        norm_state, norm_guidance, g_xyz = self._normalize_state_and_guidance(
            state, guidance_pose, apply_guidance_noise, noise_scale_override
        )
        dist_to_key = torch.norm(g_xyz - state[:, :3], dim=-1, keepdim=True) * 2.0
        f_s = self.state_encoder(norm_state)
        f_g = self.guidance_encoder(torch.cat([norm_guidance, dist_to_key], dim=-1))
        if mask_pointcloud or pointcloud is None:
            f_pc = torch.zeros((B, self.cfg.pcd_embed_dim), device=state.device, dtype=f_s.dtype)
        else:
            rel_ee = (pointcloud - state[:, :3].unsqueeze(1)) * 4.0
            rel_g = (pointcloud - g_xyz.unsqueeze(1)) * 4.0
            f_pc = self.pcd_encoder(torch.cat([rel_ee, rel_g], dim=-1))
        return torch.cat([f_s, f_g, f_pc], dim=-1)

    def compute_loss(
        self, state, guidance_pose, actions, pointcloud=None, mask_pointcloud=False,
        guidance_noise_scale=None, guidance_traj=None,
    ) -> torch.Tensor:
        B = actions.shape[0]
        x0 = self._to_policy_target(state, actions)
        cond = self.encode_condition(state, guidance_pose, pointcloud, mask_pointcloud, True, guidance_noise_scale)

        # Log-uniform noise level + adjacent level for consistency regularization
        u = torch.rand((B,), device=state.device)
        log_min, log_max = math.log(self.sigma_min), math.log(self.sigma_max)
        sigma1 = torch.exp(log_min + u * (log_max - log_min))
        sigma2 = torch.clamp(sigma1 * 0.65, min=self.sigma_min)

        eps = torch.randn_like(x0)
        x_s1 = x0 + sigma1.view(B, 1, 1) * eps
        x_s2 = x0 + sigma2.view(B, 1, 1) * eps

        pred1 = self._preconditioned_x0(x_s1, sigma1, cond)
        with torch.no_grad():
            pred2 = self._preconditioned_x0(x_s2, sigma2, cond)

        # Direct x0 denoising MSE + self-consistency loss
        loss_x0 = F.mse_loss(pred1, x0)
        loss_cons = F.mse_loss(pred1, pred2)
        return loss_x0 + self.cfg.bikc_consistency_weight * loss_cons

    @torch.no_grad()
    def predict_action(
        self, state, guidance_pose, pointcloud=None, mask_pointcloud=False,
        num_inference_steps=None, eta=0.0, generator=None, guidance_traj=None,
    ) -> torch.Tensor:
        """Ultra-fast 2-step Consistency sampling (default 2 steps vs 10 DDIM)."""
        self.eval()
        B = state.shape[0]
        device = state.device
        cond = self.encode_condition(state, guidance_pose, pointcloud, mask_pointcloud, False)
        steps = 2 if num_inference_steps is None else max(1, min(num_inference_steps, 4))

        # Multistep consistency sampling: sigma_max -> intermediate -> x0
        sigmas = torch.linspace(self.sigma_max, 0.25, steps, device=device)
        x = torch.randn((B, self.cfg.action_chunk, self.cfg.action_dim), device=device, generator=generator) * self.sigma_max
        for i, sig in enumerate(sigmas):
            s_batch = torch.full((B,), float(sig.item()), device=device)
            x0_hat = torch.clamp(self._preconditioned_x0(x, s_batch, cond), -5.0, 5.0)
            if i + 1 < len(sigmas):
                sig_next = sigmas[i + 1]
                z = torch.randn(x.shape, device=device, generator=generator)
                x = x0_hat + torch.sqrt(torch.clamp(sig_next**2 - self.sigma_min**2, min=1e-6)) * z
            else:
                x = x0_hat
        return self._from_policy_target(state, x)


# =============================================================================
# 8. HoMeR-Cond (arXiv:2506.01185): 3D Distance Saliency + 50% Guidance Dropout
# =============================================================================
class HoMeRCondPolicy(BasePoseGuidedPolicy):
    """HoMeR-Cond: Uncolored PCD + distance-weighted 3D saliency map + 50% training guidance dropout."""

    def __init__(self, config: Optional[SurveyPolicyConfig] = None):
        super().__init__(config)
        # 4 channels: [rel_ee_xyz(3), distance_weighted_saliency(1)]
        self.pcd_encoder = MultiScalePointNet(in_channels=4, out_dim=self.cfg.pcd_embed_dim, use_mean_pool=True)
        self.state_encoder = StateEncoder(self.cfg.state_dim, out_dim=self.cfg.state_embed_dim)
        self.guidance_encoder = GuidancePoseEncoder(self.cfg.guidance_dim, out_dim=self.cfg.guidance_embed_dim)
        cond_dim = self.cfg.state_embed_dim + self.cfg.guidance_embed_dim + self.cfg.pcd_embed_dim
        self.noise_pred_net = ConditionalUnet1D(
            action_dim=self.cfg.action_dim,
            global_cond_dim=cond_dim,
            diffusion_step_embed_dim=self.cfg.diffusion_step_embed_dim,
            down_dims=self.cfg.unet_down_dims,
        )

    def encode_condition(
        self, state, guidance_pose, pointcloud=None, mask_pointcloud=False,
        apply_guidance_noise=False, noise_scale_override=None,
    ) -> torch.Tensor:
        B = state.shape[0]
        device = state.device
        norm_state, norm_guidance, g_xyz = self._normalize_state_and_guidance(
            state, guidance_pose, apply_guidance_noise, noise_scale_override
        )
        # HoMeR-Cond: 50% random guidance dropout during Stage 2 training so policy doesn't over-rely on noisy VLM!
        if self.training and (not mask_pointcloud) and self.cfg.guidance_dropout_prob > 0.0:
            keep = (torch.rand((B, 1), device=device) >= self.cfg.guidance_dropout_prob).float()
        else:
            keep = torch.ones((B, 1), device=device)

        f_s = self.state_encoder(norm_state)
        f_g = self.guidance_encoder(norm_guidance) * keep

        if mask_pointcloud or pointcloud is None:
            f_pc = torch.zeros((B, self.cfg.pcd_embed_dim), device=device, dtype=f_s.dtype)
        else:
            rel_ee = (pointcloud - state[:, :3].unsqueeze(1)) * 4.0
            dist_g = torch.norm(pointcloud - g_xyz.unsqueeze(1), dim=-1, keepdim=True)
            saliency = torch.exp(-(dist_g**2) / (2.0 * (self.cfg.saliency_sigma ** 2))) * keep.unsqueeze(1)
            f_pc = self.pcd_encoder(torch.cat([rel_ee, saliency], dim=-1))
        return torch.cat([f_s, f_g, f_pc], dim=-1)

    def compute_loss(
        self, state, guidance_pose, actions, pointcloud=None, mask_pointcloud=False,
        guidance_noise_scale=None, guidance_traj=None,
    ) -> torch.Tensor:
        B = actions.shape[0]
        a0 = self._to_policy_target(state, actions)
        k = torch.randint(0, self.cfg.num_train_timesteps, (B,), device=state.device, dtype=torch.long)
        eps = torch.randn_like(a0)
        ak = self.sqrt_alphas_cumprod[k].view(B, 1, 1) * a0 + self.sqrt_one_minus_alphas_cumprod[k].view(B, 1, 1) * eps
        cond = self.encode_condition(state, guidance_pose, pointcloud, mask_pointcloud, True, guidance_noise_scale)
        return F.mse_loss(self.noise_pred_net(ak, k, cond), eps)

    @torch.no_grad()
    def predict_action(
        self, state, guidance_pose, pointcloud=None, mask_pointcloud=False,
        num_inference_steps=None, eta=0.0, generator=None, guidance_traj=None,
    ) -> torch.Tensor:
        self.eval()
        cond = self.encode_condition(state, guidance_pose, pointcloud, mask_pointcloud, False)
        return self._ddim_sample_from_net(self.noise_pred_net, state, cond, num_inference_steps, eta, generator)


# =============================================================================
# 9. ChainedDiffuser / HDP (CoRL 2023 / CVPR 2024): Keypose-Anchored Cross-Attn + Smoothness
# =============================================================================
class ChainedDiffuserPolicy(BasePoseGuidedPolicy):
    """ChainedDiffuser / HDP: Keypose-anchored scene cross-attention diffuser + kinematic velocity regularization."""

    def __init__(self, config: Optional[SurveyPolicyConfig] = None):
        super().__init__(config)
        d_tok = 128
        self.state_encoder = StateEncoder(self.cfg.state_dim, out_dim=self.cfg.state_embed_dim)
        self.guidance_encoder = GuidancePoseEncoder(self.cfg.guidance_dim, out_dim=self.cfg.guidance_embed_dim)
        # Subsampled 3D scene tokens via strided point MLP + Multihead Cross-Attention from keypose query
        self.pt_mlp = nn.Sequential(
            nn.Linear(6, 64), nn.LayerNorm(64), nn.Mish(),
            nn.Linear(64, d_tok), nn.LayerNorm(d_tok),
        )
        self.query_proj = nn.Linear(self.cfg.state_embed_dim + self.cfg.guidance_embed_dim, d_tok)
        self.cross_attn = nn.MultiheadAttention(embed_dim=d_tok, num_heads=4, batch_first=True)
        self.attn_norm = nn.LayerNorm(d_tok)

        cond_dim = self.cfg.state_embed_dim + self.cfg.guidance_embed_dim + d_tok
        self.noise_pred_net = ConditionalUnet1D(
            action_dim=self.cfg.action_dim,
            global_cond_dim=cond_dim,
            diffusion_step_embed_dim=self.cfg.diffusion_step_embed_dim,
            down_dims=self.cfg.unet_down_dims,
        )

    def encode_condition(
        self, state, guidance_pose, pointcloud=None, mask_pointcloud=False,
        apply_guidance_noise=False, noise_scale_override=None,
    ) -> torch.Tensor:
        B = state.shape[0]
        norm_state, norm_guidance, g_xyz = self._normalize_state_and_guidance(
            state, guidance_pose, apply_guidance_noise, noise_scale_override
        )
        f_s = self.state_encoder(norm_state)
        f_g = self.guidance_encoder(norm_guidance)
        q = self.query_proj(torch.cat([f_s, f_g], dim=-1)).unsqueeze(1)  # (B, 1, d_tok)

        if mask_pointcloud or pointcloud is None:
            f_pc = torch.zeros((B, 128), device=state.device, dtype=f_s.dtype)
        else:
            # Pool 512 points into 64 geometric tokens via reshape-max for fast cross-attention
            rel_ee = (pointcloud - state[:, :3].unsqueeze(1)) * 4.0
            rel_g = (pointcloud - g_xyz.unsqueeze(1)) * 4.0
            pt_feat = self.pt_mlp(torch.cat([rel_ee, rel_g], dim=-1))  # (B, 512, 128)
            N = pt_feat.shape[1]
            n_tok = 64
            if N >= n_tok and N % n_tok == 0:
                kv = pt_feat.view(B, n_tok, N // n_tok, -1).max(dim=2).values
            else:
                kv = pt_feat
            attn_out, _ = self.cross_attn(q, kv, kv)
            f_pc = self.attn_norm((q + attn_out).squeeze(1))
        return torch.cat([f_s, f_g, f_pc], dim=-1)

    def compute_loss(
        self, state, guidance_pose, actions, pointcloud=None, mask_pointcloud=False,
        guidance_noise_scale=None, guidance_traj=None,
    ) -> torch.Tensor:
        B = actions.shape[0]
        a0 = self._to_policy_target(state, actions)
        k = torch.randint(0, self.cfg.num_train_timesteps, (B,), device=state.device, dtype=torch.long)
        eps = torch.randn_like(a0)
        sqrt_ab = self.sqrt_alphas_cumprod[k].view(B, 1, 1)
        sqrt_omb = self.sqrt_one_minus_alphas_cumprod[k].view(B, 1, 1)
        ak = sqrt_ab * a0 + sqrt_omb * eps

        cond = self.encode_condition(state, guidance_pose, pointcloud, mask_pointcloud, True, guidance_noise_scale)
        eps_pred = self.noise_pred_net(ak, k, cond)
        loss_eps = F.mse_loss(eps_pred, eps)

        # HDP / ChainedDiffuser kinematic velocity consistency on predicted x0 (weighted by SNR)
        pred_x0 = (ak - sqrt_omb * eps_pred) / torch.clamp(sqrt_ab, min=0.1)
        v_pred = pred_x0[:, 1:, :3] - pred_x0[:, :-1, :3]
        v_gt = a0[:, 1:, :3] - a0[:, :-1, :3]
        snr_w = (sqrt_ab ** 2).detach()
        loss_vel = torch.mean(snr_w * (v_pred - v_gt) ** 2)
        return loss_eps + self.cfg.chained_vel_reg_weight * loss_vel

    @torch.no_grad()
    def predict_action(
        self, state, guidance_pose, pointcloud=None, mask_pointcloud=False,
        num_inference_steps=None, eta=0.0, generator=None, guidance_traj=None,
    ) -> torch.Tensor:
        self.eval()
        cond = self.encode_condition(state, guidance_pose, pointcloud, mask_pointcloud, False)
        return self._ddim_sample_from_net(self.noise_pred_net, state, cond, num_inference_steps, eta, generator)


SURVEY_METHODS: dict[str, type[BasePoseGuidedPolicy]] = {
    "gravmad": GravMADPolicy,
    "hamster3d": HAMSTER3DPolicy,
    "oasis": OASISPolicy,
    "disco": DISCOPolicy,
    "vlm_tdp": VLMTDPPolicy,
    "poseinsert": PoseInsertPolicy,
    "bikc_plus": BiKCPlusPolicy,
    "homer_cond": HoMeRCondPolicy,
    "chained_diffuser": ChainedDiffuserPolicy,
}


def build_survey_policy(method: str, config: Optional[SurveyPolicyConfig] = None) -> BasePoseGuidedPolicy:
    """Instantiate one of the reproduced survey baseline policies by name."""
    key = method.lower()
    if key not in SURVEY_METHODS:
        raise ValueError(f"Unknown survey method '{method}'. Available: {sorted(SURVEY_METHODS.keys())}")
    cfg = config or SurveyPolicyConfig(method=key)
    cfg.method = key
    return SURVEY_METHODS[key](cfg)
