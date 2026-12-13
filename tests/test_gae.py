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


@pytest.mark.parametrize("prediction_type", ["sample", "v_prediction", "epsilon"])
def test_v2_prediction_types_pointnet_v2_multistep_guidance(prediction_type: str) -> None:
    cfg = GAEPolicyConfig(
        action_dim=8,
        state_dim=8,
        guidance_dim=8,
        guidance_horizon=4,
        action_chunk=8,
        num_points=512,
        unet_down_dims=(64, 128),
        prediction_type=prediction_type,
        pcd_encoder_type="pointnet_v2",
        use_pcd_gate=True,
        pcd_gate_init=0.05,
        guidance_noise_scale=0.10,
        guidance_noise_max_scale=0.50,
        state_jitter_std=0.01,
        relative_pcd_z=True,
    )
    policy = GAEDiffusionPolicy(cfg)
    B = 4
    state = torch.randn(B, 8)
    guidance = torch.randn(B, 4, 8)
    actions = torch.randn(B, 8, 8)
    pcd = torch.randn(B, 512, 3)

    loss_s1 = policy.compute_loss(state, guidance, actions, pointcloud=None, mask_pointcloud=True)
    loss_s2 = policy.compute_loss(state, guidance, actions, pointcloud=pcd, mask_pointcloud=False)
    assert torch.isfinite(loss_s1) and torch.isfinite(loss_s2)

    pred = policy.predict_action(state, guidance, pointcloud=pcd)
    assert pred.shape == (B, 8, 8)
    assert torch.isfinite(pred).all()
    q_norms = pred[..., 3:7].norm(dim=-1)
    assert torch.allclose(q_norms, torch.ones_like(q_norms), atol=1e-4)


def test_temporal_action_ensembler_se3_single_and_batched() -> None:
    from gae.policy.temporal_ensemble import TemporalActionEnsembler

    # Single-arm with antipodal quaternions (+q vs -q represent same rotation)
    ens = TemporalActionEnsembler(action_chunk=8, action_dim=8, decay=0.5)
    c1 = np.zeros((8, 8), dtype=np.float32)
    c1[:, :3] = 0.5
    c1[:, 6] = 1.0  # quat [0, 0, 0, +1]
    c1[:, 7] = 1.0
    a0 = ens.update(c1, step=0)
    assert np.allclose(a0[:3], 0.5, atol=1e-5)
    assert np.isclose(np.linalg.norm(a0[3:7]), 1.0, atol=1e-5)

    c2 = c1.copy()
    c2[:, 6] = -1.0  # antipodal [0, 0, 0, -1] must NOT cancel +1 to zero!
    a1 = ens.update(c2, step=1)
    assert np.isclose(np.linalg.norm(a1[3:7]), 1.0, atol=1e-5)
    assert a1[6] > 0.99

    # Batched rollout (B=4, H=8, D=16 dual-arm)
    ens_b = TemporalActionEnsembler(action_chunk=8, action_dim=16, decay=0.5, batch_size=4)
    cb = np.zeros((4, 8, 16), dtype=np.float32)
    cb[:, :, 6] = 1.0
    cb[:, :, 14] = 1.0
    out_b = ens_b.update(cb, step=0)
    assert out_b.shape == (4, 16)


def test_libero_virtual_se3_roundtrip_and_pchip_spline() -> None:
    from gae.sim.libero_env import (
        build_libero_bspline_from_demo,
        demo_to_virtual_se3_targets,
        sample_multistep_guidance,
        virtual_se3_to_libero_osc,
    )

    T = 60
    states = np.zeros((T, 8), dtype=np.float32)
    states[:, 0] = np.linspace(-0.2, 0.1, T)
    states[:, 1] = np.sin(np.linspace(0, 1.5, T)) * 0.15
    states[:, 2] = 0.9 + 0.05 * np.cos(np.linspace(0, 2.0, T))
    states[:, 6] = 1.0  # identity quat
    states[20:45, 7] = 1.0

    actions_7d = np.random.default_rng(0).uniform(-0.8, 0.8, size=(T, 7)).astype(np.float32)
    actions_7d[:, 6] = np.where(states[:, 7] >= 0.5, 1.0, -1.0)

    se3_targets = demo_to_virtual_se3_targets(states, actions_7d)
    assert se3_targets.shape == (T, 8)
    for t in (0, 15, 30, 59):
        recovered = virtual_se3_to_libero_osc(se3_targets[t], states[t])
        assert np.allclose(recovered[:6], actions_7d[t, :6], atol=1e-4)
        assert recovered[6] == actions_7d[t, 6]

    dense, kf_idx, _ = build_libero_bspline_from_demo(states, num_waypoints=0, interpolation="pchip")
    assert dense.shape == (T, 8)
    assert np.allclose(dense[0, :3], states[0, :3], atol=1e-4)
    assert np.allclose(dense[-1, :3], states[-1, :3], atol=1e-4)
    pg4 = sample_multistep_guidance(dense, current_step=10, offsets=(2, 4, 8, 16))
    assert pg4.shape == (4, 8)



@pytest.mark.parametrize(
    "method",
    ["gravmad", "hamster3d", "oasis", "disco", "vlm_tdp", "poseinsert", "bikc_plus", "homer_cond", "chained_diffuser"],
)
def test_survey_baseline_models_forward_and_loss(method: str) -> None:
    from gae.baselines.survey_models import SurveyPolicyConfig, build_survey_policy

    cfg = SurveyPolicyConfig(method=method, unet_down_dims=(32, 64), num_inference_steps=2)
    policy = build_survey_policy(method, cfg)
    B = 2
    state = torch.randn(B, 8)
    guidance = torch.randn(B, 8)
    actions = torch.randn(B, 8, 8)
    pcd = torch.randn(B, 64, 3)

    loss_s1 = policy.compute_loss(state, guidance, actions, pointcloud=None, mask_pointcloud=True)
    loss_s2 = policy.compute_loss(state, guidance, actions, pointcloud=pcd, mask_pointcloud=False)
    assert torch.isfinite(loss_s1) and torch.isfinite(loss_s2)

    pred = policy.predict_action(state, guidance, pointcloud=pcd, num_inference_steps=2)
    assert pred.shape == (B, 8, 8)
    assert torch.isfinite(pred).all()


@pytest.mark.parametrize("action_dim,state_dim,rel", [(8, 8, True), (16, 16, True), (7, 8, False)])
def test_gae_v2_policy_all_action_spaces(action_dim: int, state_dim: int, rel: bool) -> None:
    from gae.policy.gae_v2 import GAEv2Config, GAEv2Policy

    cfg = GAEv2Config(
        action_dim=action_dim,
        state_dim=state_dim,
        guidance_dim=state_dim,
        unet_down_dims=(32, 64),
        num_inference_steps=2,
        relative_action=rel,
        use_goal_in_pcd=False,
    )
    policy = GAEv2Policy(cfg)
    B = 2
    state = torch.randn(B, state_dim)
    guidance = torch.randn(B, state_dim)
    actions = torch.randn(B, 8, action_dim)
    pcd = torch.randn(B, 64, 3)

    loss_s1 = policy.compute_loss(state, guidance, actions, pointcloud=None, mask_pointcloud=True)
    loss_s2 = policy.compute_loss(state, guidance, actions, pointcloud=pcd, mask_pointcloud=False)
    assert torch.isfinite(loss_s1) and torch.isfinite(loss_s2)

    pred = policy.predict_action(state, guidance, pointcloud=pcd, num_inference_steps=2)
    assert pred.shape == (B, 8, action_dim)
    assert torch.isfinite(pred).all()


@pytest.mark.parametrize("action_dim", [8, 16])
def test_gae_dit_action_expert_forward_loss_and_checkpoint(tmp_path, action_dim: int) -> None:
    from gae.policy.dit_action_expert import GAEDiTActionExpert, GAEDiTConfig
    from gae.training.appf_trainer import load_gae_checkpoint, save_gae_checkpoint

    cfg = GAEDiTConfig.from_preset(
        "tiny",
        action_dim=action_dim,
        state_dim=action_dim,
        guidance_dim=action_dim,
        guidance_horizon=4,
        action_chunk=8,
        num_points=64,
        num_inference_steps=4,
    )
    model = GAEDiTActionExpert(cfg)
    B = 2
    state = torch.randn(B, action_dim)
    guidance = torch.randn(B, 4, action_dim)
    actions = torch.randn(B, 8, action_dim)
    pcd = torch.randn(B, 64, 3)

    loss_s1 = model.compute_loss(state, guidance, actions, pointcloud=None, mask_pointcloud=True)
    loss_s2 = model.compute_loss(state, guidance, actions, pointcloud=pcd, mask_pointcloud=False)
    assert torch.isfinite(loss_s1) and torch.isfinite(loss_s2)

    pred = model.predict_action(state, guidance, pointcloud=pcd, num_inference_steps=4)
    assert pred.shape == (B, 8, action_dim)
    assert torch.isfinite(pred).all()

    ckpt_path = save_gae_checkpoint(tmp_path / f"dit_{action_dim}d.pt", model)
    loaded, _ = load_gae_checkpoint(ckpt_path, device="cpu")
    assert isinstance(loaded, GAEDiTActionExpert)
    assert loaded.cfg.action_dim == action_dim


def test_gae_dit_1b_parameter_count_spec() -> None:
    """Verify standalone GAE-DiT-1B preset exceeds 1.0B parameters analytically without allocating 4GB on CPU."""
    from gae.policy.dit_action_expert import GAEDiTConfig

    cfg = GAEDiTConfig.from_preset("1b", action_dim=8, state_dim=8, guidance_dim=8, guidance_horizon=6)
    D = cfg.hidden_dim
    # Per block: qkv(3D^2) + proj(D^2) + mlp(8D^2) + adaLN(6D^2) = 18 D^2
    approx_params = cfg.num_layers * 18 * D * D
    assert approx_params >= 1_000_000_000, f"Expected >=1B params, got {approx_params:,}"


def test_dual_arm_16d_limits_embodiments_dexterous_and_drivers() -> None:
    from gae.embodiments.hardware_adapters import (
        DUAL_ARM_EMBODIMENT_REGISTRY,
        END_EFFECTOR_REGISTRY,
        RobotDriverMapper,
        build_dual_arm_16d_limit_spec,
    )

    assert len(DUAL_ARM_EMBODIMENT_REGISTRY) >= 3
    assert len(END_EFFECTOR_REGISTRY) >= 3
    assert any(ee.is_dexterous for ee in END_EFFECTOR_REGISTRY.values())

    spec = build_dual_arm_16d_limit_spec()
    assert len(spec.names) == 16
    raw_chunk = np.zeros((8, 16), dtype=np.float32)
    raw_chunk[:, 0] = 2.5   # intentionally out of workspace x bound -> must clamp!
    raw_chunk[:, 6] = 1.0
    raw_chunk[:, 14] = 1.0
    raw_chunk[:, 7] = 1.5   # out of gripper [0, 1] -> must clamp!
    audit = spec.audit_and_clamp(raw_chunk)
    assert audit["action_dim"] == 16
    assert audit["finite"] is True
    assert audit["all_raw_within_bounds"] is False
    assert audit["clamped_chunk"][:, 0].max() <= spec.high[0] + 1e-5
    assert audit["clamped_chunk"][:, 7].max() <= 1.0 + 1e-5

    # Verify driver mappings across dexterous hand + RoboTwin + ROS2
    mapper = RobotDriverMapper(
        DUAL_ARM_EMBODIMENT_REGISTRY["dual_iiwa"],
        END_EFFECTOR_REGISTRY["robotiq_3f_dexterous"],
    )
    s16 = np.array([0.1, -0.2, 0.9, 0, 0, 0, 1, 0.0, 0.1, 0.2, 0.9, 0, 0, 0, 1, 0.0], dtype=np.float32)
    osc = mapper.se3_16d_to_robosuite_osc(s16, s16)
    assert osc.shape == (20,)  # 6+4 per arm for 3-finger dexterous hand!
    rt = mapper.se3_16d_to_robotwin_endpose(s16)
    assert len(rt["vector_16d"]) == 16 and len(rt["hand_dof_left"]) == 4
    ros2 = mapper.se3_16d_to_ros2_driver_msg(s16)
    assert ros2["safety_audit"]["finite"] is True


def test_action_jerk_suppression_metric_ge_75pct() -> None:
    from gae.eval.smoothness import compute_jerk_suppression_report

    rng = np.random.default_rng(7)
    t = np.linspace(0, 2.0, 60)
    smooth = np.zeros((60, 8), dtype=np.float32)
    smooth[:, 0] = 0.2 * np.sin(t)
    smooth[:, 1] = 0.2 * np.cos(t)
    smooth[:, 2] = 0.8 + 0.1 * t
    smooth[:, 6] = 1.0

    noisy = smooth.copy()
    noisy[:, :3] += rng.normal(0.0, 0.012, size=(60, 3)).astype(np.float32)
    report = compute_jerk_suppression_report([noisy], [smooth], dt=0.05, threshold_pct=75.0)
    assert report["jerk_rms_suppression_pct"] >= 75.0
    assert report["passed"] is True


def test_int8_quantization_engine_cpu_roundtrip() -> None:
    from gae.deploy.quant_engine import compute_model_memory_mb, quantize_policy_int8
    from gae.policy.dit_action_expert import GAEDiTActionExpert, GAEDiTConfig

    cfg = GAEDiTConfig.from_preset("tiny", action_dim=8, state_dim=8, guidance_dim=8, guidance_horizon=2, num_points=32)
    model = GAEDiTActionExpert(cfg).eval()
    fp_mem = compute_model_memory_mb(model)
    q_model = quantize_policy_int8(model, min_features=32, use_torchao_if_available=False)
    q_mem = compute_model_memory_mb(q_model)
    assert q_mem["int8_quantized_params"] > 0
    assert q_mem["model_size_mb"] < fp_mem["model_size_mb"]

    s = torch.randn(1, 8)
    g = torch.randn(1, 2, 8)
    pc = torch.randn(1, 32, 3)
    out = q_model.predict_action(s, g, pc, num_inference_steps=2)
    assert out.shape == (1, 8, 8) and torch.isfinite(out).all()


