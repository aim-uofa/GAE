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

## Repository Structure

```text
GAE/
├── assets/                          # Paper diagrams (pipeline, APPF, keyframe annotation)
├── configs/
│   ├── gae_appf_pretrain.yaml       # APPF Stage 1 (Action Pre-training, masked pointcloud)
│   ├── gae_appf_finetune.yaml       # APPF Stage 2 (Pointcloud Fine-tuning, noise=0.10)
│   └── vlm_sft_qwen25vl.yaml        # LlamaFactory SFT config for Qwen2.5-VL-7B (1k steps, bs=32)
├── gae/
│   ├── interface/
│   │   ├── geometry.py              # Camera<->Base SE(3), (u,v,d) unprojection, 512-pt uncolored pcd
│   │   ├── spline.py                # B-spline & linear SE(3) interpolation, stride-8 guidance sampling
│   │   ├── replanner.py             # Closed-loop trajectory update (Section 3.2, Eqs. 1-2)
│   │   └── keyframe.py              # Kinetic & uniform keyframes + LlamaFactory ShareGPT formatter
│   ├── vlm/
│   │   └── planner.py               # Model-agnostic VLM planners (Qwen2.5-VL, InternVL3, Oracle)
│   ├── policy/
│   │   ├── encoders.py              # PointNet (512 uncolored pts), State MLP, Guidance Pose MLP
│   │   ├── unet1d.py                # Conv1D Conditional U-Net with FiLM conditioning
│   │   ├── diffusion_policy.py      # GAE Diffusion Policy (DDPM 500 / DDIM 10, single & dual arm)
│   │   └── ik_baseline.py           # Direct VLM + IK baseline
│   ├── training/
│   │   └── appf_trainer.py          # Two-stage APPF trainer + w/o APPF joint baseline
│   ├── eval/
│   │   └── metrics.py               # Appendix Table 6 trajectory planning metrics
│   └── sim/
│       └── tabletop_env.py          # Calibrated RGB-D tabletop benchmark (clutter, novel views, noise)
├── scripts/
│   ├── prepare_vlm_sft_data.py      # Export kinetic/uniform keyframes to LlamaFactory ShareGPT JSON
│   ├── train_gae_appf.py            # Train GAE via two-stage APPF (and optional w/o APPF baseline)
│   ├── eval_gae_benchmark.py        # Depth noise, novel viewpoint, B-spline vs Linear ablations
│   └── run_closed_loop_demo.py      # Online closed-loop replanning demo under goal perturbation
└── tests/
    └── test_gae.py                  # Unit & integration test suite
```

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

Results reproduced out of the box with `scripts/train_gae_appf.py` and `scripts/eval_gae_benchmark.py` (40 randomized cluttered episodes per condition, 12.2M-parameter Frozen GAE, 10-step DDIM):

### Depth Noise Robustness & Obstacle Avoidance

| Depth Noise | `VLM + IK` SR / Coll | **Frozen GAE (APPF)** SR / Coll |
| :---: | :---: | :---: |
| **0 cm** | 0.0% / 100.0% | **52.5% / 7.5%** |
| **1 cm** | 0.0% / 100.0% | **52.5% / 7.5%** |
| **10 cm** | 0.0% / 100.0% | **40.0% / 12.5%** |
| **50 cm** | 0.0% / 70.0% | **5.0% / 10.0%** |

### Zero-Shot Novel Viewpoint Generalization (Frozen GAE)

| Camera Viewpoint | Seen in Training? | Success Rate | Collision Rate | Cover-F1 ↑ | DTW ↓ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `front` | Yes | 52.5% | 7.5% | 0.908 | 0.0139 |
| `left_novel` | **No** | **52.5%** | **7.5%** | **0.908** | **0.0139** |
| `right_novel` | **No** | **52.5%** | **7.5%** | **0.909** | **0.0140** |
| `high_novel` | **No** | **52.5%** | **10.0%** | **0.912** | **0.0139** |

### Interpolation Ablation (B-Spline vs. Linear)

| Interpolation | Success Rate ↑ | Cover-F1 ↑ | Mean Orthogonal Dist ↓ |
| :---: | :---: | :---: | :---: |
| **B-Spline (Ours)** | **52.5%** | **0.908** | **0.0186 m** |
| Linear | 50.0% | 0.774 | 0.0268 m |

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
