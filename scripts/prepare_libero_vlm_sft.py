#!/usr/bin/env python3
"""Fast parallel extraction of ALL 1,600 LIBERO VLM SFT samples (40 train demos/task x 40 tasks).

Only renders t=0 initial agentview RGB + calibrated camera (K, T_wc) per demo (~35s total
across 12 parallel OSMesa workers) and pairs with kinetic sparse 3D waypoints (u, v, d, quat, grip).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time
from pathlib import Path

import h5py
import numpy as np

from gae.interface.geometry import project_base_to_uvd
from gae.sim.libero_env import (
    LIBERO_SUITES,
    build_libero_bspline_from_demo,
    extract_libero_state_8d_from_h5,
    find_libero_hdf5,
)


def _worker(job: tuple) -> list[dict]:
    os.environ["MUJOCO_GL"] = "osmesa"
    suite_name, task_id, dataset_root_str, img_dir_str, train_demos, num_waypoints = job

    from PIL import Image
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix

    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    h5_path = find_libero_hdf5(suite_name, task.name, Path(dataset_root_str))
    img_dir = Path(img_dir_str)
    img_dir.mkdir(parents=True, exist_ok=True)

    env = OffScreenRenderEnv(bddl_file_name=bddl_file, camera_heights=128, camera_widths=128, camera_depths=False)
    env.seed(task_id)
    env.reset()
    K = get_camera_intrinsic_matrix(env.sim, "agentview", 128, 128)
    T_wc = get_camera_extrinsic_matrix(env.sim, "agentview")

    records = []
    with h5py.File(h5_path, "r") as f:
        demo_keys = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[-1]))
        for dk in demo_keys[:train_demos]:
            d = f["data"][dk]
            states_8d = extract_libero_state_8d_from_h5(d)
            if len(states_8d) < 10:
                continue
            _, _, kf_poses = build_libero_bspline_from_demo(states_8d, num_waypoints=num_waypoints, noise_m=0.0)

            env.sim.set_state_from_flattened(d["states"][0])
            env.sim.forward()
            obs = env.env._get_observations(force_update=True)
            rgb = obs["agentview_image"][::-1, :, :]
            img_path = img_dir / f"{suite_name}_t{task_id:02d}_{dk}.png"
            Image.fromarray(rgb).save(img_path)

            uvd = project_base_to_uvd(kf_poses[:, :3], K, 128, 128, cam_to_base=T_wc, uvd_norm=1000.0)
            records.append(
                {
                    "suite": suite_name,
                    "task_id": task_id,
                    "task_name": task.name,
                    "instruction": task.language,
                    "demo_key": dk,
                    "image_path": str(img_path),
                    "waypoints_uvd": np.round(uvd, 3).tolist(),
                    "waypoints_world": np.round(kf_poses[:, :3], 4).tolist(),
                    "waypoints_quat": np.round(kf_poses[:, 3:7], 4).tolist(),
                    "gripper_states": [int(g >= 0.5) for g in kf_poses[:, 7]],
                }
            )
    env.close()
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suites", nargs="+", default=list(LIBERO_SUITES))
    parser.add_argument("--dataset-root", type=Path, default=Path("/home/tiger/libero_datasets"))
    parser.add_argument("--output-dir", type=Path, default=Path("/home/tiger/GAE/data/libero_gae"))
    parser.add_argument("--train-demos-per-task", type=int, default=40)
    parser.add_argument("--num-waypoints", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=12)
    args = parser.parse_args()

    from libero.libero import benchmark

    t0 = time.time()
    bdict = benchmark.get_benchmark_dict()
    img_dir = args.output_dir / "vlm_images_full"
    jobs = []
    for s_name in args.suites:
        suite = bdict[s_name]()
        for tid in range(suite.n_tasks):
            jobs.append((s_name, tid, str(args.dataset_root), str(img_dir), args.train_demos_per_task, args.num_waypoints))

    all_recs = []
    with cf.ProcessPoolExecutor(max_workers=args.num_workers) as ex:
        for recs in ex.map(_worker, jobs):
            all_recs.extend(recs)

    out_jsonl = args.output_dir / "vlm_sft_manifest_1600.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps(r) + "\n")
    print(f"Saved {len(all_recs)} LIBERO VLM SFT records -> {out_jsonl} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
