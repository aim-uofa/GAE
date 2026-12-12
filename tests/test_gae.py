"""Comprehensive unit & integration tests for GAE (ICML 2026)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gae.eval.metrics import compute_trajectory_metrics
from gae.interface.geometry import (
    crop_and_downsample_pointcloud,
    inject_depth_noise,
    project_base_to_uvd,
    transform_poses_camera_to_base,
    unproject_depth_to_uncolored_pointcloud,
    unproject_uvd_to_base,
)
from gae.interface.keyframe import (
    extract_keyframes_kinetic,
    extract_keyframes_uniform,
    format_llamafactory_sft_sample,
)
from gae.interface.replanner import ClosedLoopTrajectoryReplanner
from gae.interface.spline import interpolate_pose_trajectory, sample_guidance_poses
from gae.policy.diffusion_policy import GAEDiffusionPolicy, GAEPolicyConfig
from gae.policy.ik_baseline import VLMIKBaseline
from gae.sim.tabletop_env import TabletopGAEEnv, build_appf_datasets
from gae.training.appf_trainer import (
    APPFTrainConfig,
    APPFTrainer,
    GAETrajectoryDataset,
    load_gae_checkpoint,
    save_gae_checkpoint,
)
from gae.vlm.planner import parse_vlm_plan_json


def test_camera_base_projection_roundtrip() -> None:
    env = TabletopGAEEnv(seed=0)
    cam = env.cameras["left_novel"]
    pts_base = np.array([[0.45, -0.10, 0.12], [0.52, 0.15, 0.25], [0.40, 0.0, 0.05]], dtype=np.float32)

    uvd = project_base_to_uvd(pts_base, cam.intrinsics, cam.width, cam.height, cam.cam_to_base, uvd_norm=1000.0)
    recovered = unproject_uvd_to_base(uvd, cam.intrinsics, cam.width, cam.height, cam.cam_to_base, uvd_norm=1000.0)
    assert np.allclose(pts_base, recovered, atol=1e-4)

    poses_cam = np.array([[0.1, -0.05, 0.8, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    poses_base = transform_poses_camera_to_base(poses_cam, cam.cam_to_base)
    assert poses_base.shape == (1, 7)
    assert np.isclose(np.linalg.norm(poses_base[0, 3:7]), 1.0, atol=1e-5)


def test_uncolored_512_pointcloud_and_depth_noise() -> None:
    H, W = 64, 64
    K = np.array([[60.0, 0.0, 32.0], [0.0, 60.0, 32.0], [0.0, 0.0, 1.0]])
    depth = np.full((H, W), 0.75, dtype=np.float32)
    noisy = inject_depth_noise(depth, max_noise_m=0.10, seed=1)
    assert np.max(np.abs(noisy - depth)) <= 0.1001

    pts = unproject_depth_to_uncolored_pointcloud(noisy, K, stride=1)
    assert pts.ndim == 2 and pts.shape[1] == 3
    pcd_512 = crop_and_downsample_pointcloud(pts, num_points=512, method="uniform", seed=2)
    assert pcd_512.shape == (512, 3)


def test_bspline_vs_linear_and_guidance_sampling() -> None:
    wps = np.array(
        [[0.3, -0.1, 0.25], [0.4, -0.1, 0.10], [0.45, 0.0, 0.28], [0.5, 0.15, 0.15], [0.52, 0.2, 0.06]],
        dtype=np.float32,
    )
    grips = np.array([0.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32)

    bs = interpolate_pose_trajectory(wps, waypoints_gripper=grips, num_steps=40, method="bspline")
    lin = interpolate_pose_trajectory(wps, waypoints_gripper=grips, num_steps=40, method="linear")
    assert bs["poses"].shape == (40, 8)
    assert lin["poses"].shape == (40, 8)
    assert np.allclose(bs["positions"][0], wps[0], atol=1e-4)
    assert np.allclose(bs["positions"][-1], wps[-1], atol=1e-4)

    pg = sample_guidance_poses(bs["poses"], current_step=4, stride=8)
    assert pg.shape == (8,)
    assert np.allclose(pg, bs["poses"][12])


def test_closed_loop_trajectory_replanner_directional_consistency() -> None:
    wps_init = np.array([[0.3, 0.0, 0.2], [0.4, 0.0, 0.2], [0.5, 0.0, 0.2], [0.6, 0.0, 0.2]], dtype=np.float32)
    init = interpolate_pose_trajectory(wps_init, num_steps=32, method="bspline")

    # Updated plan shifts destination laterally while keeping early points behind merge step
    wps_new = np.array([[0.3, 0.0, 0.2], [0.42, 0.02, 0.2], [0.52, 0.08, 0.22], [0.62, 0.15, 0.22]], dtype=np.float32)
    replanner = ClosedLoopTrajectoryReplanner(transition_steps=8, remaining_steps_per_segment=8)
    merged = replanner.merge(init["poses"], init["velocities"], merge_step_idx=12, new_waypoints_pos=wps_new)

    assert merged.directional_score > 0.0
    assert merged.selected_waypoint_idx >= 1
    assert np.allclose(merged.merged_positions[0], init["positions"][12], atol=1e-5)
    assert np.allclose(merged.merged_positions[-1], wps_new[-1], atol=1e-4)


def test_kinetic_keyframes_and_vlm_json_roundtrip() -> None:
    T = 40
    poses = np.zeros((T, 8), dtype=np.float32)
    poses[:, 0] = np.linspace(0.3, 0.6, T)
    poses[15:32, 7] = 1.0  # grasp at 15, release at 32

    kf_kin = extract_keyframes_kinetic(poses, poses[:, 7], num_waypoints=5)
    kf_uni = extract_keyframes_uniform(T, num_waypoints=5)
    assert len(kf_kin) == 5 and len(kf_uni) == 5
    assert 0 in kf_kin and (T - 1) in kf_kin
    assert 15 in kf_kin and 32 in kf_kin  # kinetic detector captures exact gripper state transitions

    # Test single-arm and dual-arm ShareGPT formatting + VLM JSON parsing
    sample = format_llamafactory_sft_sample(
        image_path="img.png",
        instruction="Pick cube and place in bin",
        waypoints_uvd=[[200, 300, 0.75], [500, 400, 0.80]],
        target_quat=[0.0, 0.0, 0.0, 1.0],
        gripper_states=[0.0, 1.0],
        arm="dual",
        right_waypoints_uvd=[[700, 300, 0.76], [800, 450, 0.81]],
        right_target_quat=[0.0, 0.0, 0.0, 1.0],
        right_gripper_states=[0.0, 0.0],
    )
    parsed = parse_vlm_plan_json(sample["conversations"][1]["value"])
    assert parsed.waypoints_uvd.shape == (2, 3)
    assert parsed.right_waypoints_uvd is not None and parsed.right_waypoints_uvd.shape == (2, 3)


@pytest.mark.parametrize("action_dim", [8, 16])
def test_gae_diffusion_policy_single_and_dual_arm(action_dim: int) -> None:
    cfg = GAEPolicyConfig(
        action_dim=action_dim,
        state_dim=action_dim,
        guidance_dim=action_dim,
        action_chunk=8,
        num_points=512,
        num_train_timesteps=500,
        num_inference_steps=10,
    )
    policy = GAEDiffusionPolicy(cfg)
    B = 4
    state = torch.randn(B, action_dim)
    guidance = torch.randn(B, action_dim)
    actions = torch.randn(B, 8, action_dim)
    pcd = torch.randn(B, 512, 3)

    # Stage 1 (pointcloud masked) vs Stage 2 (unmasked)
    loss_s1 = policy.compute_loss(state, guidance, actions, pointcloud=None, mask_pointcloud=True)
    loss_s2 = policy.compute_loss(state, guidance, actions, pointcloud=pcd, mask_pointcloud=False)
    assert torch.isfinite(loss_s1) and torch.isfinite(loss_s2)

    pred = policy.predict_action(state, guidance, pointcloud=pcd)
    assert pred.shape == (B, 8, action_dim)
    assert torch.isfinite(pred).all()

    ik = VLMIKBaseline(action_chunk=8)
    ik_chunk = ik.predict_action(state[0].numpy(), guidance[0].numpy())
    assert ik_chunk.shape == (8, action_dim)


def test_appf_two_stage_smoke_and_checkpoint_io(tmp_path) -> None:
    s1, s2 = build_appf_datasets(num_stage1_episodes=6, num_stage2_episodes=6, num_steps=24, action_chunk=8, seed=0)
    ds1 = GAETrajectoryDataset(s1["states"], s1["guidance_poses"], s1["action_chunks"])
    ds2 = GAETrajectoryDataset(s2["states"], s2["guidance_poses"], s2["action_chunks"], s2["pointclouds"])

    policy = GAEDiffusionPolicy(GAEPolicyConfig(unet_down_dims=(64, 128)))
    trainer = APPFTrainer(
        policy,
        APPFTrainConfig(stage1_epochs=2, stage2_epochs=2, stage1_batch_size=32, stage2_batch_size=16, device="cpu"),
    )
    h1 = trainer.train_stage1_action_pretrain(ds1, verbose=False)
    h2 = trainer.train_stage2_pointcloud_finetune(ds2, verbose=False)
    assert len(h1) == 2 and len(h2) == 2

    ckpt = save_gae_checkpoint(tmp_path / "gae.pt", trainer.ema_policy)
    loaded, _ = load_gae_checkpoint(ckpt, device="cpu")
    out = loaded.predict_action(ds2.states[:2], ds2.guidance_poses[:2], ds2.pointclouds[:2])
    assert out.shape == (2, 8, 8)


def test_table6_trajectory_metrics() -> None:
    t = np.linspace(0.0, 1.0, 20)
    gt = np.stack([t, np.sin(t), np.zeros_like(t)], axis=1)
    m_exact = compute_trajectory_metrics(gt, gt, cover_eps=0.03)
    assert m_exact["cover_f1"] == 1.0
    assert m_exact["lcss_sim"] == 1.0
    assert m_exact["dtw"] == 0.0
    assert m_exact["hausdorff"] == 0.0

    pred_shifted = gt + np.array([0.0, 0.02, 0.0])
    m_shift = compute_trajectory_metrics(pred_shifted, gt, cover_eps=0.03)
    assert m_shift["cover_f1"] == 1.0
    assert m_shift["mean_orth_dist"] <= 0.021
    assert set(m_shift.keys()) == {
        "cover_f1", "cover_precision", "cover_recall", "dtw",
        "endpoint_err", "startpoint_err", "frechet", "hausdorff",
        "max_orth_dist", "mean_orth_dist", "median_orth_dist", "lcss_sim",
    }
