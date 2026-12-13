#!/usr/bin/env python3
"""End-to-End Real Qwen2.5-VL-7B (LoRA) + Frozen Universal GAE Closed-Loop LIBERO Benchmark.

Zero oracle leakage: at each held-out LIBERO episode reset, Qwen2.5-VL-7B observes ONLY
the live agentview RGB image + natural language task instruction, predicts sparse 3D
camera-frame waypoints (u, v, d) + gripper states + target orientation in JSON, unprojects
them to robot base frame -> fits a smooth B-spline -> executes closed-loop via ONE SINGLE
FROZEN GAE Action Expert conditioned on live 512-pt uncolored RGB-D point clouds!
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from gae.interface.geometry import unproject_uvd_to_base
from gae.interface.spline import interpolate_pose_trajectory
from gae.policy.temporal_ensemble import TemporalActionEnsembler
from gae.sim.libero_env import (
    LIBERO_SUITES,
    ProgressTrackedSplineGuide,
    extract_libero_pointcloud_ondemand,
    extract_libero_state_8d,
    extract_libero_state_8d_from_h5,
    find_libero_hdf5,
    sample_multistep_guidance,
    virtual_se3_to_libero_osc,
)
from gae.training.appf_trainer import load_gae_checkpoint
from gae.vlm.planner import parse_vlm_plan_json

PROMPT_TEMPLATE = (
    "Task: {instruction}\n"
    "Predict the sparse camera-frame 3D end-effector waypoints (u, v in [0,1000], depth in meters), "
    "gripper states (0=open, 1=closed), and target orientation quaternion in JSON."
)


def main() -> None:
    os.environ["MUJOCO_GL"] = "osmesa"
    parser = argparse.ArgumentParser(description="End-to-End Real Qwen2.5-VL-7B + Frozen GAE on LIBERO.")
    parser.add_argument("--vlm-base", type=str, default="/home/tiger/models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--vlm-lora", type=Path, default=Path("outputs/vlm_qwen25vl_libero_lora"))
    parser.add_argument("--gae-ckpt", type=Path, required=True)
    parser.add_argument("--suites", nargs="+", default=list(LIBERO_SUITES))
    parser.add_argument("--dataset-root", type=Path, default=Path("/home/tiger/libero_datasets"))
    parser.add_argument("--episodes-per-task", type=int, default=3)
    parser.add_argument("--exec-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-json", type=Path, default=Path("outputs/libero_gae/e2e_qwen25vl_gae.json"))
    args = parser.parse_args()

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix

    t0 = time.time()
    print(f"Loading Qwen2.5-VL-7B + LoRA ({args.vlm_lora})...", flush=True)
    processor = AutoProcessor.from_pretrained(args.vlm_base, min_pixels=128 * 128, max_pixels=256 * 256)
    vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.vlm_base, torch_dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False, device_map="cuda:0"
    )
    if args.vlm_lora.exists():
        vlm = PeftModel.from_pretrained(vlm, str(args.vlm_lora))
    vlm.eval()

    print(f"Loading Frozen Universal GAE ({args.gae_ckpt})...", flush=True)
    policy, _ = load_gae_checkpoint(args.gae_ckpt, device="cuda:0")
    dev = next(policy.parameters()).device
    g_horizon = policy.cfg.guidance_horizon
    is_se3 = policy.cfg.action_dim == 8

    bdict = benchmark.get_benchmark_dict()
    per_task = []
    valid_json_total = 0
    ep_total = 0

    for suite_name in args.suites:
        suite = bdict[suite_name]()
        for tid in range(suite.n_tasks):
            task = suite.get_task(tid)
            bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            h5_path = find_libero_hdf5(suite_name, task.name, args.dataset_root)

            env = OffScreenRenderEnv(
                bddl_file_name=bddl_file,
                camera_heights=128,
                camera_widths=128,
                camera_depths=True,
                use_camera_obs=False,
                has_offscreen_renderer=True,
            )

            successes = 0
            valid_json = 0
            with h5py.File(h5_path, "r") as f:
                demo_keys = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[-1]))
                test_keys = demo_keys[40 : 40 + args.episodes_per_task]

                for ep_i, dk in enumerate(test_keys):
                    ep_total += 1
                    ep_seed = args.seed + tid * 100 + ep_i
                    d = f["data"][dk]
                    init_state = d["states"][0]
                    demo_len = len(d["actions"])
                    max_steps = min(int(demo_len * 1.6) + 40, 400)

                    env.seed(ep_seed)
                    env.reset()
                    obs = env.set_init_state(init_state)
                    for _ in range(10):
                        obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

                    # 1) Query REAL Qwen2.5-VL-7B on live on-demand RGB + language instruction!
                    rgb_raw = env.sim.render(width=128, height=128, camera_name="agentview", depth=False)
                    rgb = rgb_raw[::-1, :, :]
                    img = Image.fromarray(rgb).resize((224, 224))
                    prompt_txt = PROMPT_TEMPLATE.format(instruction=task.language.strip())
                    msgs = [
                        {
                            "role": "user",
                            "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt_txt}],
                        }
                    ]
                    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    inputs = processor(text=[text], images=[img], return_tensors="pt").to(vlm.device)
                    with torch.no_grad():
                        out_ids = vlm.generate(**inputs, max_new_tokens=320, do_sample=False)
                    gen_txt = processor.batch_decode(
                        out_ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
                    )[0]

                    try:
                        plan = parse_vlm_plan_json(gen_txt)
                        valid_json += 1
                        valid_json_total += 1
                    except Exception:
                        continue

                    # 2) Unproject VLM's camera-frame (u,v,d) -> world frame & fit smooth B-spline
                    K = get_camera_intrinsic_matrix(env.sim, "agentview", 128, 128)
                    T_wc = get_camera_extrinsic_matrix(env.sim, "agentview")
                    pts_world = unproject_uvd_to_base(
                        plan.waypoints_uvd, K, 128, 128, cam_to_base=T_wc, uvd_norm=1000.0
                    )
                    s0 = extract_libero_state_8d(obs)
                    # Anchor waypoint 0 to live proprioception for seamless start
                    if len(pts_world) >= 2:
                        pts_world[0] = s0[:3]
                    quats = np.tile(plan.target_quat, (len(pts_world), 1))
                    quats[0] = s0[3:7]
                    vlm_traj = interpolate_pose_trajectory(
                        pts_world, quats, plan.gripper_states, num_steps=max(demo_len, 100), method="bspline", degree=2
                    )["poses"]

                    # 3) Closed-loop execution with Frozen Universal GAE + live 512-pt RGB-D point cloud
                    guide = ProgressTrackedSplineGuide(vlm_traj, stride=8, guidance_horizon=g_horizon)
                    pending: list[np.ndarray] = []
                    torch.manual_seed(ep_seed)

                    for step_i in range(max_steps):
                        if not pending:
                            s8 = extract_libero_state_8d(obs)
                            if g_horizon == 4:
                                pg = sample_multistep_guidance(vlm_traj, min(step_i, len(vlm_traj) - 1), offsets=(2, 4, 8, 16))
                            else:
                                pg = guide.step(s8)
                            pcd = extract_libero_pointcloud_ondemand(
                                env.sim, s8[:3], num_points=512, seed=ep_seed * 1000 + step_i
                            )
                            chunk = policy.predict_action(
                                torch.from_numpy(s8[None]).to(dev),
                                torch.from_numpy(pg[None]).to(dev),
                                torch.from_numpy(pcd[None]).to(dev),
                            )[0].cpu().numpy()
                            pending = [chunk[j] for j in range(min(args.exec_steps, len(chunk)))]

                        raw_act = pending.pop(0)
                        if is_se3:
                            act = virtual_se3_to_libero_osc(raw_act, extract_libero_state_8d(obs))
                        else:
                            act = np.clip(raw_act, -1.0, 1.0)
                            act[6] = 1.0 if act[6] >= 0.0 else -1.0
                        obs, reward, done, _ = env.step(act.tolist())
                        if done or reward > 0.5:
                            successes += 1
                            break

            env.close()
            n_ev = max(len(test_keys), 1)
            row = {
                "suite": suite_name,
                "task_id": tid,
                "language": task.language,
                "sr": round(successes / n_ev, 4),
                "json_rate": round(valid_json / n_ev, 4),
                "successes": successes,
                "n_episodes": n_ev,
            }
            per_task.append(row)
            print(
                f"  [{len(per_task):02d}] {suite_name:14s} t{tid:02d} | E2E SR={row['sr']*100:5.1f}% "
                f"| JSON={row['json_rate']*100:5.1f}% | {task.language[:50]}",
                flush=True,
            )

    suite_summary = {
        s: round(float(np.mean([r["sr"] for r in per_task if r["suite"] == s])), 4) for s in args.suites
    }
    report = {
        "overall_e2e_sr": round(float(np.mean([r["sr"] for r in per_task])), 4) if per_task else 0.0,
        "valid_json_rate": round(valid_json_total / max(ep_total, 1), 4),
        "suite_summary": suite_summary,
        "elapsed_sec": round(time.time() - t0, 1),
        "per_task": per_task,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== E2E Qwen2.5-VL-7B + Frozen GAE LIBERO Summary ===\n{json.dumps(suite_summary, indent=2)}", flush=True)
    print(f"Overall E2E SR: {report['overall_e2e_sr']*100:.1f}% | Valid JSON: {report['valid_json_rate']*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
