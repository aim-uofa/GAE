#!/usr/bin/env python3
"""LoRA SFT for Qwen2.5-VL-7B-Instruct as High-Level Sparse 3D VLM Planner on LIBERO (Section 3.1).

Fine-tunes `Qwen2.5-VL-7B-Instruct` to map (agentview RGB, language instruction) ->
structured JSON containing sparse camera-frame 3D waypoints (u, v, d), gripper states,
and target orientation quaternion, directly driving the Frozen GAE Action Expert on LIBERO.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from PIL import Image
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


PROMPT_TEMPLATE = (
    "Task: {instruction}\n"
    "Predict the sparse camera-frame 3D end-effector waypoints (u, v in [0,1000], depth in meters), "
    "gripper states (0=open, 1=closed), and target orientation quaternion in JSON."
)


def format_target_json(rec: dict) -> str:
    """Format compact, deterministic JSON target matching `parse_vlm_plan_json`."""
    wps = []
    for uvd, g in zip(rec["waypoints_uvd"], rec["gripper_states"]):
        wps.append(
            {
                "uvd": [int(round(uvd[0])), int(round(uvd[1])), round(float(uvd[2]), 3)],
                "gripper": int(g),
            }
        )
    # Use median/grasp target quaternion (index len//2) as canonical target orientation
    quats = rec["waypoints_quat"]
    q_tgt = [round(float(x), 3) for x in quats[len(quats) // 2]]
    payload = {
        "waypoints_3d": wps,
        "target_quat": q_tgt,
    }
    return json.dumps(payload, separators=(",", ":"))


class LiberoVLMDataset(Dataset):
    def __init__(self, manifest_path: Path):
        self.records = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        return self.records[idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA SFT Qwen2.5-VL-7B on LIBERO 3D Waypoints.")
    parser.add_argument("--model-path", type=str, default="/home/tiger/models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--manifest", type=Path, default=Path("/home/tiger/GAE/data/libero_gae/vlm_sft_manifest.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/vlm_qwen25vl_libero_lora"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    ds = LiberoVLMDataset(args.manifest)
    print(f"Loaded {len(ds)} LIBERO VLM SFT records from {args.manifest}", flush=True)

    processor = AutoProcessor.from_pretrained(args.model_path, min_pixels=128 * 128, max_pixels=256 * 256)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
        device_map="cuda:0",
    )

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01
    )
    total_steps = max((len(ds) * args.epochs) // (args.batch_size * args.grad_accum), 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    def _collate_batch(batch_recs: list[dict]) -> dict[str, torch.Tensor]:
        full_texts, prompt_texts, images = [], [], []
        for rec in batch_recs:
            img = Image.open(rec["image_path"]).convert("RGB").resize((224, 224))
            images.append(img)
            user_prompt = PROMPT_TEMPLATE.format(instruction=rec["instruction"].strip())
            target_str = format_target_json(rec)
            msg_prompt = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": user_prompt},
                    ],
                }
            ]
            msg_full = msg_prompt + [{"role": "assistant", "content": [{"type": "text", "text": target_str}]}]
            prompt_texts.append(processor.apply_chat_template(msg_prompt, tokenize=False, add_generation_prompt=True))
            full_texts.append(processor.apply_chat_template(msg_full, tokenize=False, add_generation_prompt=False))

        batch_full = processor(text=full_texts, images=images, padding=True, return_tensors="pt")
        batch_prompt = processor(text=prompt_texts, images=images, padding=True, return_tensors="pt")

        labels = batch_full["input_ids"].clone()
        pad_id = processor.tokenizer.pad_token_id
        for i in range(len(batch_recs)):
            # Count non-pad prompt tokens to mask user prompt from cross-entropy loss
            p_len = int((batch_prompt["input_ids"][i] != pad_id).sum().item())
            # Find start of sequence (in case of left padding)
            non_pad_pos = (batch_full["input_ids"][i] != pad_id).nonzero(as_tuple=False)
            start = int(non_pad_pos[0].item()) if len(non_pad_pos) > 0 else 0
            labels[i, : start + p_len] = -100
            labels[i, batch_full["input_ids"][i] == pad_id] = -100

        batch_full["labels"] = labels
        return batch_full

    model.train()
    indices = list(range(len(ds)))
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        random.shuffle(indices)
        ep_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for b_start in range(0, len(indices), args.batch_size):
            b_idx = indices[b_start : b_start + args.batch_size]
            batch = _collate_batch([ds[i] for i in b_idx])
            batch = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss / args.grad_accum
            loss.backward()
            ep_loss += float(outputs.loss.item())
            n_batches += 1

            if n_batches % args.grad_accum == 0 or (b_start + args.batch_size) >= len(indices):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        avg_loss = ep_loss / max(n_batches, 1)
        print(
            f"[Qwen2.5-VL-7B LoRA] Epoch {epoch:02d}/{args.epochs:02d} | Loss: {avg_loss:.4f} | "
            f"Steps: {global_step} | Elapsed: {time.time()-t0:.1f}s",
            flush=True,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f"Saved Qwen2.5-VL-7B LoRA planner -> {args.output_dir} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
