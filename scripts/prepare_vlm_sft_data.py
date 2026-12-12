#!/usr/bin/env python3
"""Prepare LlamaFactory ShareGPT VLM SFT data from 3D demonstration episodes (Section 3.1).

Extracts sparse 3D keyframes using either:
  - `kinetic` (default, paper Section 3.1): detects gripper kinematic state transitions
  - `uniform` (Table 12 ablation): uniformly samples K keyframes along the trajectory

Projects base-frame keyframes into camera-frame (u, v, d) and exports a ShareGPT
JSON file ready for LlamaFactory fine-tuning (`configs/vlm_sft_qwen25vl.yaml`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gae.interface.geometry import project_base_to_uvd
from gae.interface.keyframe import (
    extract_keyframes_kinetic,
    extract_keyframes_uniform,
    format_llamafactory_sft_sample,
)
from gae.sim.tabletop_env import TabletopGAEEnv


def main() -> None:
    parser = argparse.ArgumentParser(description="Export sparse 3D keyframe SFT data for LlamaFactory.")
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--num-waypoints", type=int, default=5)
    parser.add_argument("--keyframe-mode", choices=["kinetic", "uniform"], default="kinetic")
    parser.add_argument("--camera", default="front")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/vlm_sft_kinetic.json"))
    args = parser.parse_args()

    env = TabletopGAEEnv(seed=args.seed)
    cam = env.cameras[args.camera]

    samples = []
    for i in range(args.num_episodes):
        ep = env.sample_episode(num_steps=40, cluttered=True)
        if args.keyframe_mode == "kinetic":
            kf_idx = extract_keyframes_kinetic(
                ep.expert_poses, ep.expert_poses[:, 7], num_waypoints=args.num_waypoints
            )
        else:
            kf_idx = extract_keyframes_uniform(len(ep.expert_poses), num_waypoints=args.num_waypoints)

        kf_pos = ep.expert_poses[kf_idx, :3]
        kf_grip = ep.expert_poses[kf_idx, 7]
        kf_uvd = project_base_to_uvd(
            kf_pos, cam.intrinsics, cam.width, cam.height, cam_to_base=cam.cam_to_base, uvd_norm=1000.0
        )
        sample = format_llamafactory_sft_sample(
            image_path=f"images/ep_{i:04d}_{args.camera}.png",
            instruction=ep.instruction,
            waypoints_uvd=kf_uvd,
            target_quat=ep.target_quat,
            gripper_states=kf_grip,
            arm="single",
        )
        samples.append(sample)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(samples, indent=2), encoding="utf-8")
    print(f"Exported {len(samples)} ShareGPT VLM SFT samples ({args.keyframe_mode} keyframes) -> {args.output}")


if __name__ == "__main__":
    main()
