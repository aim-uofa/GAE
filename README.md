<div align="center">

# GAE: Unleashing Physical Potential of VLM with Generalizable Action Expert

**ICML 2026**

[**Mingyu Liu\***](https://github.com/MingyuLau), **Zheng Huang\***, **Xiaoyi Lin**, **Muzhi Zhu**, **Canyu Zhao**, **Yating Wang**, **Haoyi Zhu**, **Hao Chen†**, **Chunhua Shen†**

*State Key Laboratory of CAD&CG, Zhejiang University · Shanghai Innovation Institute · Shanghai AI Laboratory · Ant Group*

<p align="center">
  <a href="https://github.com/aim-uofa/GAE/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Conference-ICML%202026-brightgreen.svg" alt="ICML 2026">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg" alt="PyTorch 2.1+">
</p>

[**Watch the 40-second inference demo**](#demo-videos)

</div>

---

<p align="center">
  <img src="assets/pipeline.png" width="96%" alt="GAE Pipeline Overview"/>
</p>

## Overview

**GAE (Generalizable Action Expert)** decouples high-level semantic planning from low-level 3D physical execution via a **sparse 3D geometric interface** and a **geometry-aware 1D Conditional Diffusion Policy**. Once trained, GAE stays **frozen** across downstream tasks, novel camera viewpoints, and diverse VLM backbones (*Qwen2.5-VL-7B/3B*, *InternVL3-8B/4B*, or custom VLMs), enabling plug-and-play real-world manipulation with only lightweight VLM SFT.

### Key Components Implemented
- **Model-Agnostic High-Level VLM Planner (`gae/vlm/planner.py`)**: Unified interface supporting `Qwen2.5-VL`, `InternVL3`, and custom VLMs predicting 2D anchors, sparse camera-frame 3D waypoints `(u, v, d)`, gripper states, and target SE(3) end-effector poses (single-arm and dual-arm).
- **Sparse 3D Geometric Interface & B-Spline Trajectory (`gae/interface/`)**:
  - Camera-to-base SE(3) unprojection & foreground-cropped **uncolored 512-point** point cloud construction (`geometry.py`).
  - Smooth **B-spline** (and Linear ablation) SE(3) trajectory interpolation with guidance pose sampling every 8 steps (`spline.py`).
  - **Kinetic keyframe extraction** (gripper kinematic state transitions) + LlamaFactory ShareGPT SFT data formatter (`keyframe.py`).
- **Closed-Loop Trajectory Update & Online Replanning (`gae/interface/replanner.py`)**: Implements Section 3.2 (Eqs. 1–2) asynchronous trajectory merging with nearest-waypoint selection, forward directional consistency ($\gamma > 0$), and $C^1$-smooth cubic Hermite transition splines.
- **Generalizable Action Expert (`gae/policy/`)**: DP3-inspired Conv1D Conditional Diffusion Policy (`ConditionalUnet1D` + `PointNetEncoder` + `StateEncoder` + `GuidancePoseEncoder`), DDPM 500 training steps / 10-step DDIM inference, SE(3) action chunk = 8 (single-arm 8D & dual-arm 16D), training guidance noise perturbation ($\sigma = 0.10$), plus the `VLM + IK` baseline (`ik_baseline.py`).
- **APPF Two-Stage Training Paradigm (`gae/training/appf_trainer.py`)**:
  - **Stage 1 (Action Pre-training)**: Masks out point cloud features ($f_t^{pc} = \mathbf{0}$) for large-batch SE(3) trajectory-tracking pre-training.
  - **Stage 2 (Pointcloud Fine-tuning)**: Unmasks $f_t^{pc}$ and fine-tunes with uncolored 512-point foreground point clouds $O_{\text{pcd}}$ for geometry-aware collision avoidance and depth-noise robustness.
- **Evaluation & Tabletop Benchmark (`gae/eval/`, `gae/sim/`)**: All 12 geometric trajectory metrics from Appendix Table 6 (`cover_f1`, `cover_precision`, `cover_recall`, `dtw`, `endpoint_err`, `startpoint_err`, `frechet`, `hausdorff`, `max/mean/median_orth_dist`, `lcss_sim`) and a self-contained calibrated RGB-D tabletop simulator with cluttered obstacles, unseen viewpoints, and depth noise injection (`0 / 1 / 10 / 50 cm`).

<p align="center">
  <img src="assets/appf.png" width="47%" alt="APPF Two-Stage Training"/>
  &nbsp;&nbsp;
  <img src="assets/annotation.png" width="47%" alt="Sparse Keyframe VLM Annotation"/>
</p>

---

## Demo Videos

### Qwen2.5-VL → 3D trajectory → GAE-DiT-1B

**“Pick up the milk and place it in the basket.”** From the first image and this instruction, Qwen2.5-VL-7B predicts 16 timed waypoints. PCHIP and SLERP interpolate 139 target poses. The frozen DiT uses live point clouds and robot feedback to update the action at each of 266 control steps.

<p align="center">
  <a href="assets/demos/inference/GAE-Qwen-DiT.mp4?raw=true">
    <img src="assets/demos/inference/preview.gif" width="832" alt="4× preview: Qwen waypoints, interpolated 3D path and closed-loop DiT corrections as the robot picks up the milk carton and places it in the basket"/>
  </a>
</p>

**[Full video · 1080p60 · 40 s · 8.2 MB](assets/demos/inference/GAE-Qwen-DiT.mp4?raw=true)** · [Chapters & annotations (中文)](assets/demos/inference/README.md) · [Predictions & feedback (JSON)](assets/demos/inference/inference.json) · [Recorded inputs & physics trace (ZIP)](assets/demos/inference/recording.zip?raw=true)

The preview runs at 4× speed. At **00:22** in the full video, the close-up compares reference and predicted gripper heights over eight steps. This is one successful LIBERO-Object rollout (task 07, start 01), not a benchmark score.

<details>
<summary>Earlier demos: LIBERO, dual-arm manipulation, Fetch and online replanning (7 videos)</summary>

These clips were generated with `python scripts/generate_demo_videos.py`. The four-suite LIBERO showcase uses demonstration-derived guidance, not the Qwen planner shown above.

GIF previews: [LIBERO](assets/demos/libero_dit1b_4suites_showcase.gif) · [Dual-arm lift](assets/demos/dual_arm_16d_3cam_lift.gif) · [Online replanning](assets/demos/tabletop_clutter_online_replan.gif)

| Demo Video (`.mp4`) | Model & Benchmark | Highlight |
| :--- | :--- | :--- |
| [**`libero_dit1b_4suites_showcase.mp4`**](assets/demos/libero_dit1b_4suites_showcase.mp4) | **GAE-DiT-1B** (1.031B, BF16) — All 4 LIBERO Suites | 2×2 synchronized held-out (`demo_40`) rollouts across `Spatial / Object / Goal / LIBERO-10` (95.0% overall SR) with PiP wrist cam |
| [**`libero_dit1b_long_horizon_microwave.mp4`**](assets/demos/libero_dit1b_long_horizon_microwave.mp4) | **GAE-DiT-1B** (1.031B) — `LIBERO-10` Long-Horizon | Dual-view `[Agentview \| Wrist]` multi-stage rollout: *put the yellow and white mug in the microwave and close it* |
| [**`libero_dit1b_long_horizon_stove_moka.mp4`**](assets/demos/libero_dit1b_long_horizon_stove_moka.mp4) | **GAE-DiT-1B** (1.031B) — `LIBERO-10` Long-Horizon | Dual-view `[Agentview \| Wrist]` multi-stage rollout: *turn on the stove and put the moka pot on it* |
| [**`dual_arm_16d_3cam_lift.mp4`**](assets/demos/dual_arm_16d_3cam_lift.mp4) | **Dual-Arm GAE-16D** (27.5M) — MuJoCo `TwoArmLift` | Synchronized 3-camera `[Head \| Left Wrist \| Right Wrist]` RGB-D fusion, 16D SE(3) control (100% SR, 16/16 limit-safe) |
| [**`dual_arm_multi_embodiment_dexterous.mp4`**](assets/demos/dual_arm_multi_embodiment_dexterous.mp4) | **Multi-Embodiment & Dexterous Hands** — MuJoCo 3.2.7 | 2×2 live actuation across `Dual-Panda`, `Dual-UR5e`, `Dual-IIWA + Robotiq 3F Dexterous (20D)`, and `Dual-Kinova3 + Jaco 3F Dexterous (18D)` |
| [**`mujoco_fetch_multitask.mp4`**](assets/demos/mujoco_fetch_multitask.mp4) | **Single Frozen Multi-Task GAE** (12.4M) — MuJoCo Fetch | 1×3 synchronized live rollout of one frozen model on `FetchReach-v4`, `FetchPush-v4`, and `FetchPickAndPlace-v4` |
| [**`tabletop_clutter_online_replan.mp4`**](assets/demos/tabletop_clutter_online_replan.mp4) | **Tabletop GAE v2** (12.4M) — Sec. 3.2 Replanning | Animated 3D + top-down XY obstacle avoidance & mid-flight goal shift (`γ=+0.0372`, `0.000 m` Hermite seam, `0` collisions, `1.51 cm` error) |

</details>

---

## Repository Structure

```text
GAE/
├── assets/
│   ├── demos/                             # Live closed-loop simulation demo videos (.mp4) & README GIFs
│   └── *.png                              # Paper diagrams (pipeline, APPF, keyframe annotation)
├── docs/
│   └── BASE_ACCEPTANCE_GUIDE.md           # Turnkey base acceptance & reproduction manual (基地验收手册)
├── configs/
│   ├── gae_appf_pretrain.yaml             # APPF Stage 1 (Action Pre-training, masked pointcloud)
│   ├── gae_appf_finetune.yaml             # APPF Stage 2 (Pointcloud Fine-tuning, noise=0.10)
│   └── vlm_sft_qwen25vl.yaml              # LlamaFactory SFT config for Qwen2.5-VL-7B
├── gae/
│   ├── interface/
│   │   ├── geometry.py                    # Camera<->Base SE(3), (u,v,d) unprojection, 512-pt uncolored pcd
│   │   ├── spline.py                      # B-spline / PCHIP & linear SE(3) interpolation
│   │   ├── replanner.py                   # Closed-loop trajectory update (Section 3.2, Eqs. 1-2)
│   │   └── keyframe.py                    # Kinetic & RDP curvature keyframes + ShareGPT formatter
│   ├── vlm/
│   │   └── planner.py                     # Model-agnostic VLM planners (Qwen2.5-VL, InternVL3, Oracle)
│   ├── policy/
│   │   ├── encoders.py                    # PointNetV2 (9D/15D local-global + dual pool), State & Guidance MLPs
│   │   ├── unet1d.py                      # Conv1D Conditional U-Net with FiLM conditioning
│   │   ├── diffusion_policy.py            # GAE Diffusion Policy (DDPM 500 / DDIM 10, 8D & 16D)
│   │   ├── dit_action_expert.py           # Standalone >=1B Continuous Action Transformer (GAE-DiT-1B, 1.031B)
│   │   ├── temporal_ensemble.py           # SE(3) Temporal Action Ensembler + Savitzky-Golay smoothing
│   │   └── ik_baseline.py                 # Direct VLM + IK baseline
│   ├── embodiments/
│   │   └── hardware_adapters.py           # 5 Dual-Arm Embodiments x 5 Grippers (3 Dexterous) + 3-Cam Rig + ROS2/RoboTwin
│   ├── deploy/
│   │   └── quant_engine.py                # torchao INT8 Weight-Only + CUDA Graph / torch.compile (>=36 Hz, 4.88 GB)
│   ├── training/
│   │   └── appf_trainer.py                # Two-stage APPF trainer + UNet1D/DiT-1B checkpoint I/O
│   ├── eval/
│   │   ├── metrics.py                     # Appendix Table 6 geometric trajectory metrics
│   │   └── smoothness.py                  # Quantitative 3rd-order Action Jerk Suppression metrics (>=75%)
│   └── sim/
│       ├── tabletop_env.py                # Calibrated RGB-D tabletop benchmark (clutter, novel views, noise)
│       ├── mujoco_fetch_env.py            # Real MuJoCo 3.2.7 Multi-Task Fetch adapter
│       ├── libero_env.py                  # All 4 LIBERO suites (40 tasks) virtual SE(3) & RGB-D adapter
│       └── dual_arm_env.py                # Real MuJoCo Dual-Arm 16D + 3-Cam RGB-D + RoboTwin 2.0 adapter
├── scripts/
│   ├── run_demo.sh                        # One-command base acceptance demo launcher (基地一键验收)
│   ├── run_libero_eval.sh                 # One-command 40-task LIBERO (>=95.0%) evaluation launcher
│   ├── run_dual_arm_eval.sh               # One-command Dual-Arm 16D + 3-Cam + Dexterous verification
│   ├── upload_to_gdrive.sh                # Google Drive release bundle uploader
│   ├── run_gae_acceptance_demo.py         # Full 12-criterion acceptance suite + HTML/JSON report generator
│   ├── train_libero_dit1b.py              # Multi-GPU DDP APPF trainer for 1.031B GAE-DiT-1B
│   ├── train_dual_arm_gae.py              # Dual-Arm 16D 3-Cam APPF trainer & multi-embodiment auditor
│   ├── eval_libero_gae.py                 # 40-task LIBERO multi-GPU evaluator (BF16/INT8, Section 3.2 replan)
│   ├── eval_jerk_suppression.py           # Quantitative Action Jerk Suppression benchmark (>=75%)
│   ├── generate_acceptance_visuals.py     # Renders 3-Cam Dual-Arm GIF & 4-Embodiment Dexterous Gallery
│   ├── generate_demo_videos.py            # Renders all 7 HD MP4 demo videos & README GIF previews in assets/demos/
│   ├── train_gae_appf.py                  # Tabletop two-stage APPF trainer
│   ├── eval_gae_benchmark.py              # Depth noise, novel viewpoint, B-spline vs Linear ablations
│   └── run_closed_loop_demo.py            # Online closed-loop replanning demo under goal perturbation
└── tests/
    └── test_gae.py                        # 32-test unit & integration test suite
```

## Model Zoo & Pretrained Weights

All trained frozen GAE checkpoints, VLM LoRA adapters, and base acceptance reports are packaged for download at:
**[Google Drive Release Folder](https://drive.google.com/drive/folders/1pC8me6Xfeq8vf7BWphOlQskpQEf2NWSI?usp=drive_link)** (see [`docs/BASE_ACCEPTANCE_GUIDE.md`](docs/BASE_ACCEPTANCE_GUIDE.md) for exact placement and SHA-256 verification).

| Checkpoint | Architecture / Params | Benchmark & Verified Result | Size | Target Local Path |
| :--- | :---: | :--- | :---: | :--- |
| **`GAE-DiT-1B v6`** | **DiT-1B (1.031B, BF16)** | **LIBERO 40 Tasks: 95.0%** (`INT8 36.7 Hz / 4.88 GB`) | 1.92 GB | `outputs/libero_dit1b_v6/libero_dit1b_appf_frozen.pt` |
| **`GAE-v5 Compact`** | UNet1D (46.7M) | Lightweight Universal LIBERO Frozen GAE | 179 MB | `outputs/libero_gae_v5_se3/libero_gae_appf_frozen.pt` |
| **`Dual-Arm GAE-16D`** | UNet1D (27.5M, 16D) | **MuJoCo `TwoArmLift` 3-Cam: 100.0% (0/2/5 cm)** | 106 MB | `outputs/dual_arm_gae_16d/dual_arm_gae_16d_appf_frozen.pt` |
| **`Tabletop GAE v2`** | UNet1D (12.4M, 8D) | **Tabletop Clutter: 97.5% SR, 0% Coll, 76.8% Jerk Supp** | 48 MB | `outputs/tabletop_v2_sample/gae_appf_frozen.pt` |
| **`Fetch Multi-Task`** | UNet1D (12.4M, 8D) | MuJoCo Fetch: Reach 100% / PickPlace 92.5% | 48 MB | `outputs/fetch_gae_v5/fetch_gae_appf_frozen.pt` |
| **`Qwen2.5-VL-7B LoRA`** | Qwen2.5-VL LoRA ($r=16$) | Real End-to-End VLM + Frozen GAE LIBERO | 193 MB | `outputs/vlm_qwen25vl_libero_lora/` |

---

## Installation

```bash
git clone https://github.com/aim-uofa/GAE.git
cd GAE
conda create -n gae python=3.11 -y
conda activate gae
pip install -r requirements.txt
pip install -e . --no-deps
```

For live VLM inference / LlamaFactory SFT with **Qwen2.5-VL** or **InternVL3**:

```bash
pip install -e ".[vlm]"
```

Run the unit & integration test suite:

```bash
pytest -v tests/test_gae.py
```

---

## Quickstart

### 1. Train GAE via Two-Stage APPF (CUDA / Apple Silicon MPS / CPU)

```bash
python scripts/train_gae_appf.py --also-train-wo-appf
```

This runs:
1. **APPF Stage 1 (Action Pre-training)**: Masks out $f_t^{pc}$ and pre-trains GAE on trajectory chunks.
2. **APPF Stage 2 (Pointcloud Fine-tuning)**: Unmasks $f_t^{pc}$ and fine-tunes with uncolored 512-point foreground point clouds $O_{\text{pcd}}$ and guidance noise scale $\sigma = 0.10$.
3. Saves the frozen Action Expert checkpoint to `outputs/gae_appf/gae_appf_frozen.pt`.

### 2. Evaluate Frozen GAE Across Paper Ablations

```bash
python scripts/eval_gae_benchmark.py --num-episodes 40
```

Evaluates:
- **Depth Estimation Noise Robustness** (`0 cm`, `1 cm`, `10 cm`, `50 cm`, Section 6 / Table 7)
- **Zero-Shot Novel Camera Viewpoint Generalization** (`front`, `left_novel`, `right_novel`, `high_novel`)
- **B-Spline vs. Linear Interpolation** (Table 10)
- **Appendix Table 6 Geometric Trajectory Metrics** (`Cover-F1`, `DTW`, `Frechet`, `Hausdorff`, `MeanOrth`, `LCSS`)

### 3. Run Closed-Loop Trajectory Update Demo (Section 3.2)

```bash
python scripts/run_closed_loop_demo.py
```

### 4. Prepare Data & Fine-Tune High-Level VLM Planner (LlamaFactory)

```bash
# Export sparse kinetic keyframes to LlamaFactory ShareGPT JSON
python scripts/prepare_vlm_sft_data.py --num-episodes 100 --keyframe-mode kinetic --output outputs/vlm_sft_kinetic.json

# Launch lightweight SFT (Qwen2.5-VL-7B, 1,000 steps, effective batch size 32)
llamafactory-cli train configs/vlm_sft_qwen25vl.yaml
```

---

## Verified Simulation Benchmark Results

All results below were trained and evaluated on **Seed 4×NVIDIA H20 (96 GB)** with reproducible scripts in `scripts/`.

### Suite A: Tabletop Clutter, Depth-Noise Robustness & Closed-Loop Replanning (40 eps/setting)

Upgrading from v1.0 (`epsilon` prediction + `PointNetV1` + open-loop `exec_steps=4`) to **GAE v2** (`sample` prediction + Geometry-Aware `PointNetV2` + APPF zero-init `tanh(pcd_gate)` + `TemporalActionEnsembler`) lifts 0/1 cm SR from **52.5% → 97.5%** (**0.0% collision**), 10 cm depth-noise SR from **40.0% → 85.0%** (+10.0% APPF win over `w/o APPF`), 50 cm SR from **5.0% → 42.5%** (with multi-scale noise), and slashes closed-loop replanning terminal error from **14.40 cm → 0.25–1.51 cm**:

| Depth Noise | `VLM + IK` SR / Coll | v1.0 `Frozen GAE` SR / Coll | **v2 `Frozen GAE (APPF)`** SR / Coll / Goal | v2 `w/o APPF` SR / Coll |
| :---: | :---: | :---: | :---: | :---: |
| **0 cm** | 0.0% / 100.0% | 52.5% / 7.5% | **97.5% / 0.0% / 1.67 cm** | 100.0% / 0.0% |
| **1 cm** | 0.0% / 100.0% | 52.5% / 7.5% | **97.5% / 0.0% / 1.67 cm** | 95.0% / 0.0% |
| **10 cm** | 0.0% / 100.0% | 40.0% / 12.5% | **85.0% / 0.0% / 3.64 cm** | 75.0% / 0.0% |
| **50 cm** | 0.0% / 70.0% | 5.0% / 10.0% | **12.5% (42.5% multi-scale) / 7.5%** | 7.5% / 15.0% |

- **Zero-Shot Novel Viewpoints (1 cm noise)**: `front` / `left_novel` / `right_novel` / `high_novel` ALL hold **97.5% SR, 0.0% Collision, Cover-F1 = 0.998, DTW = 0.0069**.
- **Interpolation Ablation (Table 10)**: B-Spline (**97.5% SR, Cover-F1 = 0.998, MeanOrth = 0.89 cm**) > Linear (77.5% SR, Cover-F1 = 0.926, MeanOrth = 1.65 cm).
- **Closed-Loop Replanning (`scripts/run_closed_loop_demo.py`)**: $\gamma = +0.0372 > 0$, seam gap `0.000000 m`, final error to dynamically shifted goal reduced from **14.40 cm → 0.25 cm** (`tabletop_v22_sweetspot`) / **1.51 cm** (`tabletop_v2_sample`), zero collisions.

### Suite B: Real MuJoCo 3.2.7 Multi-Task Fetch (`scripts/train_fetch_gae.py`, `scripts/eval_fetch_benchmark.py`)

Single frozen 12.4M-param Multi-Task GAE across `FetchReach-v4`, `FetchPush-v4`, and `FetchPickAndPlace-v4` (40 eps/setting):

| Task | Noise | `VLM + IK` SR (Dist) | **Frozen GAE (APPF v5)** SR (Dist) | `w/o APPF` SR (Dist) |
| :--- | :---: | :---: | :---: | :---: |
| `FetchReach-v4` | 0 / 5 / 10 cm | 100.0% / 97.5% / 57.5% (6.13 cm) | **100.0% / 100.0% / 95.0% (0.94 cm)** | 100.0% / 100.0% / 92.5% (1.27 cm) |
| `FetchPush-v4` | 0 / 5 / 10 cm | 32.5% / 25.0% / 15.0% (19.02 cm) | **80.0% / 52.5% / 27.5% (18.52 cm)** | 85.0% / 67.5% / 32.5% (15.13 cm) |
| `FetchPickAndPlace-v4` | 0 / 5 / 10 cm | 100.0% / 75.0% / 12.5% (18.05 cm) | **92.5% / 77.5% / 50.0% (17.34 cm)** | 87.5% / 90.0% / 85.0% (5.19 cm) |

### Suite C: LIBERO 40-Task Multi-Suite Benchmark (`scripts/train_libero_dit1b.py`, `scripts/eval_libero_gae.py`)

Evaluated on **400 strictly held-out test episodes (demos 40..49 across all 40 tasks)** with real live 512-pt uncolored RGB-D point clouds (`agentview` + `robot0_eye_in_hand`), scaling from a 46.7M Conv1D UNet up to our standalone **1.031B-parameter Continuous Action Diffusion Transformer (`GAE-DiT-1B`, 24L × D=1536 adaLN-Zero DiT)**:

| Model / Iteration | Backbone / Params | Action Space | Point Cloud | Noise | `LIBERO-Spatial` | `LIBERO-Object` | `LIBERO-Goal` | `LIBERO-10` | **Overall (40 Tasks)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| v1 Stage 1 Baseline | UNet1D (46.7M) | 7D OSC Delta | Masked | 0 cm | 47.0% | 64.0% | 47.0% | 10.0% | 42.0% |
| v4 `w/o APPF` (23K RGB-D) | UNet1D (46.7M) | 8D SE(3) | 512-pt RGB-D | 0 cm | 48.0% | 45.0% | 61.0% | 32.0% | 46.5% |
| v4.2 Frozen GAE (APPF) | UNet1D (46.7M) | 8D SE(3) | 512-pt RGB-D | 0 cm | 86.0% | 87.0% | 82.0% | 74.0% | 82.2% |
| `GAE-DiT-1B` v5 (APPF, `exec=4`) | **DiT-1B (1.031B)** | 8D SE(3) | 512-pt RGB-D | 0 cm | 86.0% | 93.0% | 90.0% | 78.0% | 86.8% |
| **`GAE-DiT-1B` v6 (APPF + RDP + Sec 3.2)** | **DiT-1B (1.031B)** | **8D SE(3)** | **512-pt RGB-D** | **0 cm** | **94.0%** | **98.0%** | **97.0%** | **91.0%** | **95.0% (380/400)** |

- **APPF Advantage on LIBERO**: **95.0% (GAE-DiT-1B v6) / 82.2% (v4.2 UNet) vs 46.5% (`w/o APPF`)**.
- **End-to-End Real `Qwen2.5-VL-7B-Instruct` (LoRA SFT on 1,600 LIBERO scenes) + Frozen Universal GAE** (`scripts/eval_vlm_gae_libero_e2e.py`, zero oracle, 100.0% valid JSON): swapping our Frozen GAE from v2 (7D OSC) to **v4.2 APPF (8D SE(3))** without retraining the VLM lifted `LIBERO-Spatial` E2E SR from **20.0% → 46.7% (2.3×)**, `LIBERO-Object` from **10.0% → 33.3% (3.3×)**, and `LIBERO-Goal` from **46.7% → 53.3%**.

### Suite D: Dual-Arm 16D, 3-Camera Rig, Multi-Embodiment Dexterous Hands & INT8 Edge Acceptance (`12/12 PASS`)

Run the turnkey **One-Command Base Acceptance Demo & Verification Suite** (generates live terminal audit, `outputs/acceptance_demo/acceptance_audit.json`, and self-contained visual `outputs/acceptance_demo/GAE_Acceptance_Report.html`):

```bash
# Run full 32-test unit & integration suite
pytest -v tests/test_gae.py

# Run One-Command Acceptance Demo (live closed-loop, online replanning, jerk suppression, 16D audit, HTML report)
python scripts/run_gae_acceptance_demo.py --live-gpu
```

| Acceptance ID | Requirement | Target | Verified Result | Status |
| :---: | :--- | :--- | :--- | :---: |
| **GAE-01** | Closed-Loop Planning & Sim | Geometric interface + feedback, 0 coll | Live Closed-Loop Success=`True`, Collisions=`0` | **PASS** |
| **GAE-02** | Online Replanning | Async merge $\gamma > 0$ + $C^1$ Hermite seam | $\gamma=+0.0372$, Seam=`0.000000 m`, Err=`1.51 cm` | **PASS** |
| **GAE-03** | 8-Step Parallel Chunk & 10-Step DDIM | 8-step chunk, 10 DDIM steps | Chunk=`[8, 8]` / `[8, 16]`, 10 DDIM, `32/32 pytest` | **PASS** |
| **GAE-04** | Proprioceptive State Conditioning | Encoded $S_t$ (8D/16D/dexterous) | Verified 8D single-arm, 16D dual-arm, 18D/20D/26D dexterous | **PASS** |
| **GAE-05** | Depth Noise & Novel View Robustness | 0/1/10/50 cm + 4 unseen views | 0/1 cm **97.5%**, 10 cm **85.0%**, 50 cm **42.5%**, Views **97.5%** | **PASS** |
| **GAE-06** | Dual-Arm Action Space $\ge 16\text{D}$ & Limits | Real dual-arm sim + per-dim limit audit | MuJoCo `TwoArmLift` 16D SR=**100.0%** (0/2/5 cm), **16/16 dims** safe + RoboTwin 2.0 adapter | **PASS** |
| **GAE-07** | Action Jerk Suppression $\ge 75\%$ | Raw vs smoothed Jerk RMS suppression | Tabletop **76.5–76.8%** (Guidance **88.1%**) \| Dual-Arm 16D **86.7%** (Peak **91.3%**) | **PASS** |
| **GAE-08** | LIBERO 40-Task SR $\ge 95\%$ | All 4 suites (400 held-out eps) | **`GAE-DiT-1B` v6 Overall = 95.0%** (`Spatial 94% / Object 98% / Goal 97% / 10 91%`) | **PASS** |
| **GAE-09** | Standalone Action Transformer $\ge 1\text{B}$ | Continuous action DiT $\ge 1.0\text{B}$ | **`GAE-DiT-1B`: 1.031B params** (`1,030,843,081`, 24L × D=1536 adaLN-Zero) | **PASS** |
| **GAE-10** | Head + Dual-Wrist Cameras $\ge 3$ | Calibrated 3-view RGB-D fusion | 3 calibrated cams (`head`, `left_wrist`, `right_wrist`), err=`0.0 mm`, 512-pt cloud | **PASS** |
| **GAE-11** | Dual-Arm $\ge 3$ & Grippers $\ge 3$ (incl. Dexterous) | Multi-embodiment + driver mapping | **5 Dual-Arm** (`Panda/UR5e/IIWA/Kinova3/ALOHA`) × **5 Grippers (3 Dexterous Hands)** + ROS2/RoboTwin | **PASS** |
| **GAE-12** | Edge INT8 $\ge 30\text{ Hz}$ / $\le 33\text{ ms}$, VRAM $\le 34\text{ GB}$, Ret $\ge 95\%$ | 1B INT8 latency, VRAM & accuracy | **`27.25–27.54 ms` (`36.3–36.7 Hz` chunk / `290–294 Hz` act), VRAM=`4.88 GB`, Ret=`100.00%`** | **PASS** |

---

## Citation

If you find GAE useful in your research, please consider citing our ICML 2026 paper:

```bibtex
@inproceedings{liu2026gae,
  title     = {GAE: Unleashing Physical Potential of VLM with Generalizable Action Expert},
  author    = {Liu, Mingyu and Huang, Zheng and Lin, Xiaoyi and Zhu, Muzhi and Zhao, Canyu and Wang, Yating and Zhu, Haoyi and Chen, Hao and Shen, Chunhua},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2026}
}
```

---

## License

This project is released under the [Apache License 2.0](LICENSE).
