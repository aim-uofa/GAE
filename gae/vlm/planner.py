"""Model-Agnostic High-Level VLM Planner Interface (Section 3.1 & Appendix C).

GAE decouples semantic reasoning from motor control via a sparse 3D geometric
interface in the camera frame. Any VLM backbone capable of predicting 2D anchors,
sparse 3D waypoints (u, v, d), gripper states, and target SE(3) end-effector pose
can drive the exact same frozen Action Expert:
  - Qwen2.5-VL-7B / Qwen2.5-VL-3B (default in paper)
  - InternVL3-8B / InternVL3-4B
  - Any user-defined VLM subclassing `BaseVLMPlanner`
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from gae.interface.geometry import unproject_uvd_to_base
from gae.interface.spline import interpolate_pose_trajectory, normalize_quaternion


@dataclass
class VLMPlan:
    """Structured sparse 3D plan output from a high-level VLM planner."""

    waypoints_uvd: np.ndarray              # (M, 3) camera-frame [u, v, depth_m]
    target_quat: np.ndarray                # (4,) target EE quaternion [qx, qy, qz, qw]
    gripper_states: np.ndarray             # (M,) gripper state per waypoint (0=open, 1=closed)
    anchor_2d: Optional[np.ndarray] = None # (2,) 2D anchor point [u, v]
    raw_text: str = ""
    # Optional dual-arm extension (right arm)
    right_waypoints_uvd: Optional[np.ndarray] = None
    right_target_quat: Optional[np.ndarray] = None
    right_gripper_states: Optional[np.ndarray] = None

    def to_base_trajectory(
        self,
        intrinsics: np.ndarray,
        img_w: int,
        img_h: int,
        cam_to_base: Optional[np.ndarray] = None,
        current_ee_quat: Optional[np.ndarray] = None,
        num_steps: int = 40,
        interpolation: str = "bspline",
        uvd_norm: Optional[float] = 1000.0,
    ) -> dict[str, np.ndarray]:
        """Transform camera-frame sparse waypoints to robot base frame and fit B-spline (Section 3)."""
        pts_base = unproject_uvd_to_base(
            self.waypoints_uvd, intrinsics, img_w, img_h, cam_to_base=cam_to_base, uvd_norm=uvd_norm
        )
        m = len(pts_base)
        q_target = normalize_quaternion(self.target_quat)
        if current_ee_quat is not None and m > 1:
            q_start = normalize_quaternion(current_ee_quat)
            quats = np.tile(q_target, (m, 1))
            quats[0] = q_start
        else:
            quats = np.tile(q_target, (m, 1))

        return interpolate_pose_trajectory(
            waypoints_pos=pts_base,
            waypoints_quat=quats,
            waypoints_gripper=self.gripper_states,
            num_steps=num_steps,
            method=interpolation,
        )


def parse_vlm_plan_json(raw_text: str) -> VLMPlan:
    """Parse JSON plan emitted by a fine-tuned GAE VLM (single-arm or dual-arm)."""
    # Extract fenced ```json ... ``` block if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL)
    candidate = fenced.group(1) if fenced else raw_text
    # Fallback: find outermost JSON object
    if not fenced:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = candidate[start : end + 1]

    data = json.loads(candidate)

    def _extract_arm(d: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        wps_raw = d.get("waypoints_3d", [])
        uvd = np.asarray([w["uvd"] for w in wps_raw], dtype=np.float32).reshape(-1, 3)
        grips = np.asarray([float(w.get("gripper", 0.0)) for w in wps_raw], dtype=np.float32)
        quat = normalize_quaternion(np.asarray(d.get("target_quat", [0.0, 0.0, 0.0, 1.0]), dtype=np.float32))
        anchor = np.asarray(d["anchor_2d"], dtype=np.float32) if d.get("anchor_2d") else None
        return uvd, quat, grips, anchor

    if "left_arm" in data and "right_arm" in data:
        l_uvd, l_quat, l_grip, l_anchor = _extract_arm(data["left_arm"])
        r_uvd, r_quat, r_grip, _ = _extract_arm(data["right_arm"])
        return VLMPlan(
            waypoints_uvd=l_uvd,
            target_quat=l_quat,
            gripper_states=l_grip,
            anchor_2d=l_anchor,
            raw_text=raw_text,
            right_waypoints_uvd=r_uvd,
            right_target_quat=r_quat,
            right_gripper_states=r_grip,
        )

    uvd, quat, grips, anchor = _extract_arm(data)
    return VLMPlan(
        waypoints_uvd=uvd,
        target_quat=quat,
        gripper_states=grips,
        anchor_2d=anchor,
        raw_text=raw_text,
    )


class BaseVLMPlanner(ABC):
    """Abstract model-agnostic high-level VLM planner."""

    @abstractmethod
    def plan(
        self,
        rgb: np.ndarray,
        instruction: str,
        depth: Optional[np.ndarray] = None,
        arm: str = "single",
    ) -> VLMPlan:
        """Predict sparse 3D waypoints + target pose in camera frame from RGB(-D) and instruction."""


class Qwen25VLPlanner(BaseVLMPlanner):
    """Qwen2.5-VL-7B / 3B planner (default GAE VLM backbone, Section 3.1 & Appendix C).

    Loads any HuggingFace or LlamaFactory-SFT'd Qwen2.5-VL checkpoint (including
    LoRA adapters) via `transformers`.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        lora_adapter_path: Optional[str] = None,
        device: str = "auto",
        torch_dtype: str = "bfloat16",
        max_new_tokens: int = 384,
    ):
        self.model_id = model_id
        self.lora_adapter_path = lora_adapter_path
        self.device = device
        self.torch_dtype = torch_dtype
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._processor = None

    def _lazy_load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        dtype = getattr(torch, self.torch_dtype)
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            device_map=self.device if self.device == "auto" else None,
        )
        if self.device != "auto":
            self._model = self._model.to(self.device)
        if self.lora_adapter_path is not None:
            from peft import PeftModel

            self._model = PeftModel.from_pretrained(self._model, self.lora_adapter_path)
        self._model.eval()

    def build_prompt(self, instruction: str, arm: str = "single") -> str:
        arm_str = "dual-arm (left_arm and right_arm)" if arm == "dual" else "single-arm"
        return (
            f"Task: {instruction.strip()}\n"
            f"Predict the sparse camera-frame 3D end-effector waypoints (u, v, depth_m), "
            f"gripper states, and target orientation quaternion for {arm_str} execution in JSON."
        )

    def plan(
        self,
        rgb: np.ndarray,
        instruction: str,
        depth: Optional[np.ndarray] = None,
        arm: str = "single",
    ) -> VLMPlan:
        import torch
        from PIL import Image

        self._lazy_load()
        image = Image.fromarray(rgb.astype(np.uint8)) if isinstance(rgb, np.ndarray) else rgb
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.build_prompt(instruction, arm=arm)},
                ],
            }
        ]
        prompt_text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._processor(text=[prompt_text], images=[image], return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            out_ids = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        gen_ids = out_ids[:, inputs.input_ids.shape[1] :]
        raw_text = self._processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        plan = parse_vlm_plan_json(raw_text)

        # If depth map is provided and VLM outputs 2D-anchored points, refine z from depth map
        if depth is not None and len(plan.waypoints_uvd) > 0:
            H, W = depth.shape[:2]
            for i in range(len(plan.waypoints_uvd)):
                if plan.waypoints_uvd[i, 2] <= 0.0:
                    u_px = int(np.clip(round(plan.waypoints_uvd[i, 0] / 1000.0 * W), 0, W - 1))
                    v_px = int(np.clip(round(plan.waypoints_uvd[i, 1] / 1000.0 * H), 0, H - 1))
                    plan.waypoints_uvd[i, 2] = float(depth[v_px, u_px])
        return plan


class InternVL3Planner(BaseVLMPlanner):
    """InternVL3-8B / 4B planner wrapper (Section 6 / Table 5 cross-VLM evaluation)."""

    def __init__(
        self,
        model_id: str = "OpenGVLab/InternVL3-8B",
        device: str = "auto",
        torch_dtype: str = "bfloat16",
        max_new_tokens: int = 384,
    ):
        self.model_id = model_id
        self.device = device
        self.torch_dtype = torch_dtype
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._tokenizer = None

    def _lazy_load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        dtype = getattr(torch, self.torch_dtype)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        self._model = AutoModel.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            trust_remote_code=True,
            device_map=self.device if self.device == "auto" else None,
        ).eval()

    def plan(
        self,
        rgb: np.ndarray,
        instruction: str,
        depth: Optional[np.ndarray] = None,
        arm: str = "single",
    ) -> VLMPlan:
        self._lazy_load()
        prompt = (
            f"<image>\nTask: {instruction.strip()}\n"
            "Predict sparse camera-frame 3D waypoints (u, v, depth_m), gripper states, "
            "and target quaternion in JSON."
        )
        raw_text = self._model.chat(
            self._tokenizer,
            rgb,
            prompt,
            generation_config={"max_new_tokens": self.max_new_tokens, "do_sample": False},
        )
        return parse_vlm_plan_json(raw_text)


class OracleVLMPlanner(BaseVLMPlanner):
    """Deterministic noisy-VLM simulator for reproducible offline benchmarks & depth-noise ablations.

    Emulates a real VLM planner predicting sparse 2D+depth waypoints in camera frame
    with configurable pixel / depth estimation error, isolating Action Expert
    generalization and robustness (Section 6, Table 7).
    """

    def __init__(
        self,
        pixel_noise_std: float = 0.0,
        depth_noise_max: float = 0.0,
        seed: int = 0,
    ):
        self.pixel_noise_std = pixel_noise_std
        self.depth_noise_max = depth_noise_max
        self.rng = np.random.default_rng(seed)

    def plan(
        self,
        rgb: np.ndarray,
        instruction: str,
        depth: Optional[np.ndarray] = None,
        arm: str = "single",
    ) -> VLMPlan:
        raise NotImplementedError("Use `plan_from_keypoints(...)` with simulator ground-truth keypoints.")

    def plan_from_keypoints(
        self,
        gt_waypoints_base: np.ndarray,
        target_quat: np.ndarray,
        gripper_states: np.ndarray,
        intrinsics: np.ndarray,
        img_w: int,
        img_h: int,
        cam_to_base: Optional[np.ndarray] = None,
        depth_map: Optional[np.ndarray] = None,
    ) -> VLMPlan:
        """Project ground-truth 3D waypoints to camera (u, v, d) and perturb with VLM / depth noise."""
        from gae.interface.geometry import project_base_to_uvd

        uvd = project_base_to_uvd(
            gt_waypoints_base, intrinsics, img_w, img_h, cam_to_base=cam_to_base, uvd_norm=1000.0
        )
        if self.pixel_noise_std > 0.0:
            uvd[:, :2] += self.rng.normal(0.0, self.pixel_noise_std, size=uvd[:, :2].shape).astype(np.float32)
            uvd[:, :2] = np.clip(uvd[:, :2], 0.0, 999.0)

        if depth_map is not None:
            # Recover depth at predicted (u, v) from the (possibly noisy) depth sensor
            H, W = depth_map.shape[:2]
            for i in range(len(uvd)):
                u_px = int(np.clip(round(uvd[i, 0] / 1000.0 * W), 0, W - 1))
                v_px = int(np.clip(round(uvd[i, 1] / 1000.0 * H), 0, H - 1))
                d_sensor = float(depth_map[v_px, u_px])
                if np.isfinite(d_sensor) and d_sensor > 0.05:
                    # Blend or directly adopt depth error relative to clean depth
                    uvd[i, 2] = uvd[i, 2] + float(
                        np.clip(
                            self.rng.normal(0.0, max(self.depth_noise_max / 3.0, 1e-6)),
                            -self.depth_noise_max,
                            self.depth_noise_max,
                        )
                    )
        elif self.depth_noise_max > 0.0:
            sigma = self.depth_noise_max / 3.0
            noise = np.clip(
                self.rng.normal(0.0, sigma, size=(len(uvd),)),
                -self.depth_noise_max,
                self.depth_noise_max,
            )
            uvd[:, 2] = np.clip(uvd[:, 2] + noise.astype(np.float32), 0.1, 5.0)

        return VLMPlan(
            waypoints_uvd=uvd,
            target_quat=normalize_quaternion(target_quat),
            gripper_states=np.asarray(gripper_states, dtype=np.float32),
            anchor_2d=uvd[0, :2].copy() if len(uvd) > 0 else None,
        )
