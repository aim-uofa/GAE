"""1D Conditional Convolutional U-Net for GAE Diffusion Policy (Section 3.3 & Appendix A).

Inspired by 3D Diffusion Policy (DP3), this Conv1D U-Net predicts denoising noise
eps_theta(a_t^k, k, f_t^A) over action chunks of length H = 8 in SE(3) pose space,
with FiLM (Feature-wise Linear Modulation) conditioning on both the sinusoidal
diffusion timestep embedding and global observation/guidance embedding f_t^A.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalPosEmb(nn.Module):
    """Standard sinusoidal embedding for diffusion step k."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, k: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        scale = math.log(10000.0) / max(half - 1, 1)
        freqs = torch.exp(torch.arange(half, device=k.device, dtype=torch.float32) * -scale)
        args = k.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class Conv1dBlock(nn.Module):
    """Conv1d -> GroupNorm -> Mish."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, n_groups: int = 8):
        super().__init__()
        groups = min(n_groups, out_ch)
        while out_ch % groups != 0 and groups > 1:
            groups -= 1
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(groups, out_ch),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    """1D Residual block with FiLM (scale + shift) conditioning from [t_emb, f_t^A]."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        cond_dim: int,
        kernel_size: int = 3,
        n_groups: int = 8,
    ):
        super().__init__()
        self.conv1 = Conv1dBlock(in_ch, out_ch, kernel_size, n_groups)
        self.conv2 = Conv1dBlock(out_ch, out_ch, kernel_size, n_groups)
        self.cond_proj = nn.Sequential(
            nn.Mish(),
            nn.Linear(cond_dim, out_ch * 2),
        )
        self.residual_conv = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        scale, bias = self.cond_proj(cond).chunk(2, dim=-1)
        h = h * (1.0 + scale.unsqueeze(-1)) + bias.unsqueeze(-1)
        h = self.conv2(h)
        return h + self.residual_conv(x)


class ConditionalUnet1D(nn.Module):
    """DP3-style Conv1D Conditional U-Net operating on action chunks (B, H, A)."""

    def __init__(
        self,
        action_dim: int,
        global_cond_dim: int,
        diffusion_step_embed_dim: int = 128,
        down_dims: tuple[int, ...] = (128, 256, 512),
        kernel_size: int = 3,
        n_groups: int = 8,
    ):
        super().__init__()
        cond_dim = diffusion_step_embed_dim + global_cond_dim
        self.step_encoder = nn.Sequential(
            SinusoidalPosEmb(diffusion_step_embed_dim),
            nn.Linear(diffusion_step_embed_dim, diffusion_step_embed_dim * 2),
            nn.Mish(),
            nn.Linear(diffusion_step_embed_dim * 2, diffusion_step_embed_dim),
        )

        dims = [action_dim, *down_dims]
        in_out = list(zip(dims[:-1], dims[1:]))

        self.down_modules = nn.ModuleList()
        for idx, (d_in, d_out) in enumerate(in_out):
            is_last = idx == len(in_out) - 1
            self.down_modules.append(
                nn.ModuleList(
                    [
                        ConditionalResidualBlock1D(d_in, d_out, cond_dim, kernel_size, n_groups),
                        ConditionalResidualBlock1D(d_out, d_out, cond_dim, kernel_size, n_groups),
                        nn.Conv1d(d_out, d_out, 3, stride=2, padding=1) if not is_last else nn.Identity(),
                    ]
                )
            )

        mid_dim = down_dims[-1]
        self.mid_block1 = ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim, kernel_size, n_groups)
        self.mid_block2 = ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim, kernel_size, n_groups)

        # Mirror every down stage so all skip resolutions (including full horizon H) are fused cleanly
        self.up_modules = nn.ModuleList()
        for idx, (d_in, d_out) in enumerate(reversed(in_out[1:])):
            self.up_modules.append(
                nn.ModuleList(
                    [
                        nn.ConvTranspose1d(d_out, d_in, 4, stride=2, padding=1),
                        ConditionalResidualBlock1D(d_in * 2, d_in, cond_dim, kernel_size, n_groups),
                        ConditionalResidualBlock1D(d_in, d_in, cond_dim, kernel_size, n_groups),
                    ]
                )
            )

        self.final_conv = nn.Sequential(
            Conv1dBlock(down_dims[0], down_dims[0], kernel_size, n_groups),
            nn.Conv1d(down_dims[0], action_dim, 1),
        )

    def forward(
        self,
        noisy_action: torch.Tensor,
        timestep: torch.Tensor,
        global_cond: torch.Tensor,
    ) -> torch.Tensor:
        """Predict epsilon (B, H, A) from noisy_action (B, H, A), timestep (B,), global_cond (B, C)."""
        # Conv1d operates on (B, A, H)
        x = noisy_action.transpose(1, 2)
        t_emb = self.step_encoder(timestep)
        cond = torch.cat([t_emb, global_cond], dim=-1)

        skips: list[torch.Tensor] = []
        for idx, (res1, res2, downsample) in enumerate(self.down_modules):
            x = res1(x, cond)
            x = res2(x, cond)
            if idx < len(self.down_modules) - 1:
                skips.append(x)
            x = downsample(x)

        x = self.mid_block1(x, cond)
        x = self.mid_block2(x, cond)

        for upsample, res1, res2 in self.up_modules:
            skip = skips.pop()
            x = upsample(x)
            if x.shape[-1] != skip.shape[-1]:
                x = torch.nn.functional.interpolate(x, size=skip.shape[-1], mode="nearest")
            x = torch.cat([x, skip], dim=1)
            x = res1(x, cond)
            x = res2(x, cond)

        if x.shape[-1] != noisy_action.shape[1]:
            x = torch.nn.functional.interpolate(x, size=noisy_action.shape[1], mode="nearest")

        out = self.final_conv(x)
        return out.transpose(1, 2)
