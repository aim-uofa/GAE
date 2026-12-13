# GAE (ICML 2026) 基地验收测试手册 (Base Acceptance Guide)

本手册用于指导基地测试人员**零门槛部署、一键运行验收演示并独立复测** GAE（Generalizable Action Expert）全部 12 项核心验收指标（对照《上游模型功能达成清单》）。

---

## 1. 环境准备

```bash
# 1) 克隆代码仓库
git clone https://github.com/aim-uofa/GAE.git
cd GAE

# 2) 创建 Python 3.11 环境并安装核心依赖
conda create -n gae python=3.11 -y
conda activate gae
pip install -r requirements.txt
pip install -e . --no-deps

# 3) （可选，用于 MuJoCo 双臂仿真、LIBERO 40 任务复测及 INT8 加速）
pip install mujoco==3.2.7 robosuite==1.4.1 gymnasium-robotics imageio matplotlib torchao==0.11.0
```

> **无头服务器渲染提示**：在无显示器 Linux 服务器上运行 MuJoCo / LIBERO 时，请设置环境变量 `export MUJOCO_GL=osmesa`（需系统安装 `libosmesa6`, `libgl1`, `libegl1`）。

---

## 2. 权重文件下载与放置

全部预训练与冻结权重已整理打包至交付目录（Google Drive 链接见 README Model Zoo）：
`https://drive.google.com/drive/folders/1pC8me6Xfeq8vf7BWphOlQskpQEf2NWSI?usp=drive_link`

下载 `weights/` 目录后，按如下结构放入项目 `outputs/` 目录（校验码见 `SHA256SUMS.txt`）：

```text
GAE/outputs/
├── tabletop_v2_sample/
│   └── gae_appf_frozen.pt                     # 48 MB  | 桌面杂乱避障 & 在线重规划 (97.5% SR)
├── dual_arm_gae_16d/
│   ├── dual_arm_gae_16d_appf_frozen.pt        # 106 MB | 双臂 16D + 三路标定相机 (TwoArmLift 100.0% SR)
│   └── dual_arm_16d_report.json               # 双臂 16 维逐维限位 + 抖动抑制 + 多本体灵巧手审计记录
├── fetch_gae_v5/
│   └── fetch_gae_appf_frozen.pt               # 48 MB  | MuJoCo 多任务 Fetch (Reach 100% / PickPlace 92.5%)
├── libero_gae_v5_se3/
│   └── libero_gae_appf_frozen.pt              # 179 MB | 轻量通用 LIBERO 46.7M UNet 冻结权重
├── libero_dit1b_v6/
│   ├── libero_dit1b_appf_frozen.pt            # 1.92 GB| 1.031B 独立连续动作 DiT (LIBERO 40任务 95.0% SR)
│   └── eval_dit1b_v6_appf_0cm_40tasks.json    # 40 任务 400 留出回合完整逐任务评测记录
├── vlm_qwen25vl_libero_lora/                  # 193 MB | Qwen2.5-VL-7B 端到端 LoRA 适配器
└── acceptance_demo/
    ├── GAE_Acceptance_Report.html             # 离线自包含可视化验收报告（含动态 GIF 与全部审计表）
    ├── acceptance_audit.json                  # 12/12 机器可读验收审计清单
    ├── dual_arm_3cam_rollout.gif              # 双臂 16D [头部 | 左腕 | 右腕] 三视角实时执行动画
    ├── multi_embodiment_gallery.png           # 4 种双臂本体 × 灵巧手 MuJoCo 实景图
    ├── closed_loop_and_replanning.png         # 闭环避障 + 在线重规划 C¹ Hermite 衔接图
    ├── jerk_suppression_comparison.png        # 动作抖动抑制对比图 (>=75% 目标)
    └── int8_edge_benchmark.json               # 1.031B DiT BF16 vs INT8 延迟/显存/精度压测报告
```

---

## 3. 一键验收演示（基地推荐入口）

### 方式 A：直接查阅离线可视化验收报告
在任意浏览器中直接打开 `outputs/acceptance_demo/GAE_Acceptance_Report.html`，即可查看 12/12 项实测结论、双臂 16 维限位审计表、双臂三相机动画 GIF、灵巧手多本体实景图、在线重规划轨迹及抖动抑制曲线。

### 方式 B：一键命令行实时复现验收（约 30 秒）
```bash
# GPU 环境（含 1.031B DiT 实时 INT8 延迟/显存压测）
bash scripts/run_demo.sh --live-gpu

# 纯 CPU / 无卡环境（验证全部核心算法、32项测试、闭环避障、在线重规划、抖动抑制、16D限位与多本体驱动）
bash scripts/run_demo.sh
```

---

## 4. 分项独立复测命令

### 4.1 单元测试与集成测试（32 项）
```bash
pytest -v tests/test_gae.py
```

### 4.2 LIBERO 40 任务全量闭环复测（目标 $\ge 95\%$，实测 `95.0%`）
```bash
bash scripts/run_libero_eval.sh
# 或自定义 GPU 列表：
python scripts/eval_libero_gae.py \
  --ckpt outputs/libero_dit1b_v6/libero_dit1b_appf_frozen.pt \
  --exec-steps 1 --no-temporal-ensemble --num-samples 4 \
  --precision bf16 --curvature-rdp --closed-loop-replan \
  --gpus 0 1 2 3 --workers-per-gpu 5
```

### 4.3 双臂 16D 仿真、三路标定相机与多本体灵巧手复测
```bash
bash scripts/run_dual_arm_eval.sh
```

### 4.4 动作抖动抑制率独立复测（目标 $\ge 75\%$，实测 Tabletop `76.5–76.8%` / 规划层 `88.1%` / 双臂 `86.7%`）
```bash
python scripts/eval_jerk_suppression.py \
  --ckpt outputs/tabletop_v2_sample/gae_appf_frozen.pt \
  --num-episodes 40
```

### 4.5 在线重规划演示（目标动态偏移 + 三次 Hermite 零缝隙拼接）
```bash
python scripts/run_closed_loop_demo.py \
  --ckpt outputs/tabletop_v2_sample/gae_appf_frozen.pt
```

### 4.6 1.031B DiT INT8 端侧推理速度与显存独立压测（目标 $\ge 30\text{ Hz} / \le 33\text{ ms} / \le 34\text{ GB} / \ge 95\%$）
```bash
python -c '
import json
from gae.training.appf_trainer import load_gae_checkpoint
from gae.deploy.quant_engine import benchmark_edge_deployment

model, _ = load_gae_checkpoint("outputs/libero_dit1b_v6/libero_dit1b_appf_frozen.pt", device="cuda:0")
print(json.dumps(benchmark_edge_deployment(model, num_warmup=8, num_iters=50, num_inference_steps=10), indent=2))
'
```
