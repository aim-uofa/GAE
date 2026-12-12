"""APPF Two-Stage Training Paradigm for GAE (Section 3.3, Figure 2, Table 4).

Action Pre-training and Pointcloud Fine-tuning (APPF):
  - Stage 1 (Action Pre-training): Masks point cloud feature f_t^{pc} = 0 and trains
    on large-batch trajectory data so the diffusion policy masters smooth SE(3)
    trajectory tracking conditioned on (S_t, P_g).
  - Stage 2 (Pointcloud Fine-tuning): Unmasks f_t^{pc} and fine-tunes with uncolored
    512-point foreground point clouds O_pcd and guidance pose noise (optimal 0.10)
    so the policy acquires geometry-aware collision avoidance and local refinement
    under noisy VLM/depth predictions.
  - Also supports `w/o APPF` (joint training from scratch) for Section 6 ablations.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from gae.policy.diffusion_policy import GAEDiffusionPolicy, GAEPolicyConfig


def resolve_device(preferred: str = "auto") -> torch.device:
    """Resolve optimal available compute device (CUDA -> Apple MPS -> CPU)."""
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class GAETrajectoryDataset(Dataset):
    """Dataset of (state S_t, guidance_pose P_g, action_chunk a_t, pointcloud O_pcd)."""

    def __init__(
        self,
        states: np.ndarray,
        guidance_poses: np.ndarray,
        action_chunks: np.ndarray,
        pointclouds: Optional[np.ndarray] = None,
    ):
        self.states = torch.as_tensor(states, dtype=torch.float32)
        self.guidance_poses = torch.as_tensor(guidance_poses, dtype=torch.float32)
        self.action_chunks = torch.as_tensor(action_chunks, dtype=torch.float32)
        self.pointclouds = (
            torch.as_tensor(pointclouds, dtype=torch.float32) if pointclouds is not None else None
        )

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {
            "state": self.states[idx],
            "guidance_pose": self.guidance_poses[idx],
            "actions": self.action_chunks[idx],
        }
        if self.pointclouds is not None:
            item["pointcloud"] = self.pointclouds[idx]
        return item


@dataclass
class APPFTrainConfig:
    """Hyperparameters matching Appendix A / Table 4 of GAE (ICML 2026)."""

    lr: float = 1e-4                   # Table 4: learning rate 1e-4
    weight_decay: float = 1e-6         # Table 4: AdamW weight decay 1e-6
    stage1_epochs: int = 30
    stage1_batch_size: int = 256       # Paper scales up to 32768 on multi-GPU clusters
    stage2_epochs: int = 30
    stage2_batch_size: int = 64
    stage1_guidance_noise: float = 0.02
    stage2_guidance_noise: float = 0.10  # Table 3 optimal guidance noise scale = 0.10
    grad_clip: float = 1.0
    ema_decay: float = 0.995
    device: str = "auto"
    seed: int = 42


class APPFTrainer:
    """Two-stage APPF trainer (Stage 1 Action Pre-training -> Stage 2 Pointcloud Fine-tuning)."""

    def __init__(self, policy: GAEDiffusionPolicy, config: Optional[APPFTrainConfig] = None):
        self.cfg = config or APPFTrainConfig()
        self.device = resolve_device(self.cfg.device)
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)

        self.policy = policy.to(self.device)
        self.ema_policy = copy.deepcopy(self.policy).eval()
        for p in self.ema_policy.parameters():
            p.requires_grad_(False)
        self._ema_step = 0

    @torch.no_grad()
    def fit_normalizer(self, dataset: GAETrajectoryDataset) -> None:
        """Compute action delta & state normalization statistics and sync to policy + EMA."""
        states = dataset.states
        actions = dataset.action_chunks
        if self.policy.cfg.relative_action and states.shape[-1] == actions.shape[-1]:
            raw_act = actions - states.unsqueeze(1)
            if self.policy.cfg.action_dim == 8:
                raw_act[..., 7] = actions[..., 7]
            elif self.policy.cfg.action_dim == 16:
                raw_act[..., 7] = actions[..., 7]
                raw_act[..., 15] = actions[..., 15]
        else:
            raw_act = actions

        flat_act = raw_act.reshape(-1, raw_act.shape[-1])
        act_mean = flat_act.mean(dim=0)
        act_std = torch.clamp(flat_act.std(dim=0), min=0.02)
        state_mean = states.mean(dim=0)
        state_std = torch.clamp(states.std(dim=0), min=0.05)

        self.policy.set_normalizer(act_mean, act_std, state_mean, state_std)
        self.ema_policy.set_normalizer(act_mean, act_std, state_mean, state_std)

    @torch.no_grad()
    def _update_ema(self) -> None:
        self._ema_step += 1
        # Warmup EMA decay (Diffusers schedule) so EMA never retains random initialization lag
        d = min(self.cfg.ema_decay, (1.0 + self._ema_step) / (10.0 + self._ema_step))
        for p_ema, p in zip(self.ema_policy.parameters(), self.policy.parameters()):
            p_ema.mul_(d).add_(p, alpha=1.0 - d)

    def _run_stage(
        self,
        dataset: GAETrajectoryDataset,
        epochs: int,
        batch_size: int,
        mask_pointcloud: bool,
        guidance_noise_scale: float,
        lr: float,
        stage_name: str,
        verbose: bool = True,
    ) -> list[float]:
        loader = DataLoader(
            dataset,
            batch_size=min(batch_size, len(dataset)),
            shuffle=True,
            drop_last=False,
        )
        optimizer = torch.optim.AdamW(
            self.policy.parameters(), lr=lr, weight_decay=self.cfg.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

        history: list[float] = []
        for epoch in range(1, epochs + 1):
            self.policy.train()
            epoch_loss = 0.0
            n_batches = 0
            for batch in loader:
                state = batch["state"].to(self.device)
                guidance = batch["guidance_pose"].to(self.device)
                actions = batch["actions"].to(self.device)
                pcd = batch["pointcloud"].to(self.device) if ("pointcloud" in batch and not mask_pointcloud) else None

                optimizer.zero_grad(set_to_none=True)
                loss = self.policy.compute_loss(
                    state=state,
                    guidance_pose=guidance,
                    actions=actions,
                    pointcloud=pcd,
                    mask_pointcloud=mask_pointcloud,
                    guidance_noise_scale=guidance_noise_scale,
                )
                loss.backward()
                if self.cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_clip)
                optimizer.step()
                self._update_ema()

                epoch_loss += float(loss.item())
                n_batches += 1

            scheduler.step()
            avg_loss = epoch_loss / max(n_batches, 1)
            history.append(avg_loss)
            if verbose and (epoch == 1 or epoch == epochs or epoch % max(epochs // 5, 1) == 0):
                print(f"[{stage_name}] Epoch {epoch:03d}/{epochs:03d} | DDPM MSE Loss: {avg_loss:.5f}")

        return history

    def train_stage1_action_pretrain(
        self,
        dataset: GAETrajectoryDataset,
        fit_norm: bool = True,
        verbose: bool = True,
    ) -> list[float]:
        """APPF Stage 1: Large-batch Action Pre-training with pointcloud feature masked (f_t^{pc} = 0)."""
        if fit_norm:
            self.fit_normalizer(dataset)
        return self._run_stage(
            dataset=dataset,
            epochs=self.cfg.stage1_epochs,
            batch_size=self.cfg.stage1_batch_size,
            mask_pointcloud=True,
            guidance_noise_scale=self.cfg.stage1_guidance_noise,
            lr=self.cfg.lr,
            stage_name="APPF Stage 1 (Action Pre-train)",
            verbose=verbose,
        )

    def train_stage2_pointcloud_finetune(
        self,
        dataset: GAETrajectoryDataset,
        lr_scale: float = 0.5,
        verbose: bool = True,
    ) -> list[float]:
        """APPF Stage 2: Pointcloud Fine-tuning with uncolored 512-pt O_pcd & guidance noise 0.10."""
        if dataset.pointclouds is None:
            raise ValueError("Stage 2 Pointcloud Fine-tuning requires pointclouds in dataset.")
        # Start Stage 2 from converged Stage 1 EMA weights & reset EMA warmup counter
        self.policy.load_state_dict(self.ema_policy.state_dict())
        self._ema_step = 0
        return self._run_stage(
            dataset=dataset,
            epochs=self.cfg.stage2_epochs,
            batch_size=self.cfg.stage2_batch_size,
            mask_pointcloud=False,
            guidance_noise_scale=self.cfg.stage2_guidance_noise,
            lr=self.cfg.lr * lr_scale,
            stage_name="APPF Stage 2 (Pointcloud Fine-tune)",
            verbose=verbose,
        )

    def train_joint_from_scratch(
        self,
        dataset: GAETrajectoryDataset,
        epochs: Optional[int] = None,
        verbose: bool = True,
    ) -> list[float]:
        """Single-stage baseline (`w/o APPF`): train jointly with pointclouds from scratch."""
        self.fit_normalizer(dataset)
        return self._run_stage(
            dataset=dataset,
            epochs=epochs or self.cfg.stage2_epochs,
            batch_size=self.cfg.stage2_batch_size,
            mask_pointcloud=False,
            guidance_noise_scale=self.cfg.stage2_guidance_noise,
            lr=self.cfg.lr,
            stage_name="Baseline (w/o APPF Joint)",
            verbose=verbose,
        )


def save_gae_checkpoint(
    path: str | Path,
    policy: GAEDiffusionPolicy,
    extra_meta: Optional[dict[str, Any]] = None,
) -> Path:
    """Save GAE policy weights + config + normalizer buffers."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "policy_config": asdict(policy.cfg),
        "state_dict": policy.state_dict(),
        "meta": extra_meta or {},
    }
    torch.save(payload, out)
    return out


def load_gae_checkpoint(
    path: str | Path,
    device: str = "auto",
) -> tuple[GAEDiffusionPolicy, dict[str, Any]]:
    """Load a frozen GAE Action Expert checkpoint for downstream evaluation / deployment."""
    dev = resolve_device(device)
    payload = torch.load(path, map_location=dev, weights_only=False)
    cfg_dict = payload["policy_config"]
    cfg_dict["unet_down_dims"] = tuple(cfg_dict["unet_down_dims"])
    cfg = GAEPolicyConfig(**cfg_dict)
    policy = GAEDiffusionPolicy(cfg).to(dev)
    policy.load_state_dict(payload["state_dict"])
    policy.eval()
    return policy, payload.get("meta", {})
