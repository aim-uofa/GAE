"""Sparse 3D geometric interface between VLM planner and Generalizable Action Expert."""

from .geometry import (
    crop_and_downsample_pointcloud,
    inject_depth_noise,
    project_base_to_uvd,
    transform_poses_camera_to_base,
    unproject_depth_to_uncolored_pointcloud,
    unproject_uvd_to_base,
)
from .keyframe import (
    extract_keyframes_kinetic,
    extract_keyframes_uniform,
    format_llamafactory_sft_sample,
)
from .replanner import ClosedLoopTrajectoryReplanner
from .spline import (
    interpolate_pose_trajectory,
    normalize_quaternion,
    sample_guidance_poses,
)

__all__ = [
    "unproject_uvd_to_base",
    "project_base_to_uvd",
    "transform_poses_camera_to_base",
    "unproject_depth_to_uncolored_pointcloud",
    "crop_and_downsample_pointcloud",
    "inject_depth_noise",
    "normalize_quaternion",
    "interpolate_pose_trajectory",
    "sample_guidance_poses",
    "ClosedLoopTrajectoryReplanner",
    "extract_keyframes_kinetic",
    "extract_keyframes_uniform",
    "format_llamafactory_sft_sample",
]
