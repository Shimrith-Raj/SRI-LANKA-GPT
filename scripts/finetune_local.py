#!/usr/bin/env python3
"""
Local 4 GB VRAM-safe QLoRA Round 2 fine-tuner for SRI-LANKA-GPT.

Runs purely with PyTorch + transformers + peft + bitsandbytes (no trl/unsloth/triton)
on an NVIDIA RTX 3050 Laptop GPU (4 GB VRAM).

Strategy:
  - Backs up models/lora_qwen2.5-1.5b -> models/lora_qwen2.5-1.5b_v1_backup (once)
  - Loads unsloth/Qwen2.5-1.5B-unsloth-bnb-4bit with use_kernels=False in bfloat16
  - Attaches existing LoRA adapter as trainable
  - Freezes embed_tokens / lm_head (0 optimizer VRAM, keeps Stage 1 CPT representations intact!)
  - Trains ONLY lora_A / lora_B parameters with PagedAdamW8bit + gradient checkpointing
  - Masks prompt tokens to -100 (assistant-only cross-entropy loss)
  - Saves updated adapter + tokenizer back to models/lora_qwen2.5-1.5b/
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import bitsandbytes as bnb
import torch
from peft import PeftModel
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "unsloth/Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit"
ADAPTER_DIR = Path("models/lora_qwen2.5-1.5b")
BACKUP_DIR = Path("models/lora_qwen2.5-1.5b_v2_pre_local_backup")
DATA_PATH = Path("data/sft/sri_lanka_sft_master.jsonl")

MAX_LEN = 1024
EPOCHS = 1
GRAD_ACCUM = 8
LR = 4e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
MAX_GRAD_NORM = 1.0
SEED = 42


def tokenize_chat_assistant_only(tokenizer, messages: List[Dict[str, str]], max_len: int):
    """Tokenize a ChatML conversation and mask everything except assistant replies to -100."""
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    full_ids = tokenizer(
        full_text, add_special_tokens=False, truncation=True, max_length=max_len
    )["input_ids"]

    if not full_ids:
        return None

    # Build labels by scanning prefix lengths for every assistant turn
    labels = [-100] * len(full_ids)
    # Find spans using exact substring match on the rendered template
    marker = "<|im_start|>assistant\n"
    end_marker = "<|im_end|>"

    # Fallback: use cumulative character offsets via tokenizing prefixes
    search_pos = 0
    found_any = False
    while True:
        start = full_text.find(marker, search_pos)
        if start == -1:
            break
        content_start = start + len(marker)
        end = full_text.find(end_marker, content_start)
        if end == -1:
            end = len(full_text)
        else:
            # Include <|im_end|> so the model learns crisp stopping!
            end = end + len(end_marker)

        prefix_ids = tokenizer(
            full_text[:content_start], add_special_tokens=False, truncation=True, max_length=max_len
        )["input_ids"]
        upto_end_ids = tokenizer(
            full_text[:end], add_special_tokens=False, truncation=True, max_length=max_len
        )["input_ids"]

        tok_start = min(len(prefix_ids), len(full_ids))
        tok_end = min(len(upto_end_ids), len(full_ids))
        for i in range(tok_start, tok_end):
            labels[i] = full_ids[i]
            found_any = True

        search_pos = end

    if not found_any:
        return None

    return {
        "input_ids": torch.tensor(full_ids, dtype=torch.long),
        "attention_mask": torch.ones(len(full_ids), dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


class SFTDataset(Dataset):
    def __init__(self, items: List[dict]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


def main() -> int:
    parser = argparse.ArgumentParser(description="Local 4 GB VRAM-safe QLoRA trainer for SRI-LANKA-GPT.")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--backup", type=Path, default=BACKUP_DIR)
    parser.add_argument("--max-len", type=int, default=MAX_LEN)
    parser.add_argument("--grad-accum", type=int, default=GRAD_ACCUM)
    args = parser.parse_args()

    data_path = args.data
    epochs = args.epochs
    lr = args.lr
    backup_dir = args.backup
    max_len = args.max_len
    grad_accum = args.grad_accum

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for local fine-tuning.")
    if not data_path.exists():
        raise FileNotFoundError(f"Missing training dataset: {data_path}")
    if not ADAPTER_DIR.exists():
        raise FileNotFoundError(f"Missing LoRA adapter: {ADAPTER_DIR}")

    # Backup current adapter before overwriting (once per backup path)
    if not backup_dir.exists():
        print(f"Backing up current adapter -> {backup_dir}")
        shutil.copytree(ADAPTER_DIR, backup_dir)
    else:
        print(f"Backup already exists at {backup_dir}")

    gpu_name = torch.cuda.get_device_name(0)
    total_vram = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
    print(f"GPU: {gpu_name} ({total_vram:.0f} MB VRAM)")

    print(f"Loading tokenizer from {ADAPTER_DIR}...")
    tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_DIR))
    jinja_path = ADAPTER_DIR / "chat_template.jinja"
    if not getattr(tokenizer, "chat_template", None) and jinja_path.exists():
        tokenizer.chat_template = jinja_path.read_text(encoding="utf-8")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Tokenizing {data_path} (max_len={max_len}, assistant-only loss)...")
    raw_rows = []
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                raw_rows.append(json.loads(s))

    encoded = []
    skipped = 0
    truncated = 0
    for row in raw_rows:
        full_txt = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
        raw_len = len(tokenizer(full_txt, add_special_tokens=False)["input_ids"])
        if raw_len > max_len:
            truncated += 1
        item = tokenize_chat_assistant_only(tokenizer, row["messages"], max_len)
        if item is not None:
            encoded.append(item)
        else:
            skipped += 1
    print(f"Prepared {len(encoded)} examples (skipped {skipped}, truncated>{max_len}: {truncated}).")
    if truncated > 0:
        print(f"[WARN] {truncated} examples exceeded max_len={max_len}; consider increasing --max-len if VRAM allows.")
    if not encoded:
        raise RuntimeError("No valid training examples tokenized.")

    base_model_id = BASE_MODEL
    cfg_path = ADAPTER_DIR / "adapter_config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            base_model_id = cfg.get("base_model_name_or_path") or BASE_MODEL
        except Exception:
            pass

    print(f"Loading base model {base_model_id} (4-bit, bfloat16, use_kernels=False)...")
    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            dtype=torch.bfloat16,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            use_kernels=False,
        )
    except TypeError:
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            use_kernels=False,
        )

    base_model.config.use_cache = False

    print(f"Attaching LoRA adapter from {ADAPTER_DIR} (trainable)...")
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR), is_trainable=True)

    # Match dtype to base compute dtype (bfloat16) and FREEZE embed_tokens / lm_head
    # so they preserve Stage 1 CPT representations with 0 optimizer VRAM overhead.
    target_dtype = torch.bfloat16
    trainable_params = []
    frozen_embed_count = 0
    for name, param in model.named_parameters():
        if param.is_floating_point() and param.dtype != target_dtype:
            param.data = param.data.to(target_dtype)
        is_lora = ("lora_A" in name) or ("lora_B" in name)
        if is_lora:
            param.requires_grad = True
            trainable_params.append(param)
        else:
            param.requires_grad = False
            if "embed_tokens" in name or "lm_head" in name:
                frozen_embed_count += 1

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()

    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    alloc_mb = torch.cuda.memory_allocated(0) / (1024 * 1024)
    print(
        f"Trainable LoRA params: {n_trainable:,} / {n_total:,} "
        f"({n_trainable / max(1, n_total) * 100:.2f}%) | Frozen embed/lm_head tensors: {frozen_embed_count} | "
        f"VRAM after load: {alloc_mb:.0f} MB"
    )

    optimizer = bnb.optim.PagedAdamW8bit(
        trainable_params, lr=lr, weight_decay=WEIGHT_DECAY
    )

    loader = DataLoader(SFTDataset(encoded), batch_size=1, shuffle=True)
    steps_per_epoch = math.ceil(len(loader) / grad_accum)
    total_opt_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(total_opt_steps * WARMUP_RATIO))

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return lr * float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return lr * max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    print(
        f"\nStarting local QLoRA training: {epochs} epoch(s) | "
        f"{len(encoded)} examples | grad_accum={grad_accum} | "
        f"{total_opt_steps} optimizer steps | lr={lr} | warmup={warmup_steps}\n"
    )

    t_start = time.perf_counter()
    global_step = 0
    running_loss = 0.0
    micro_count = 0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        epoch_steps = 0
        for step_idx, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(0)
            attention_mask = batch["attention_mask"].to(0)
            labels = batch["labels"].to(0)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss / grad_accum
            loss.backward()

            loss_val = float(outputs.loss.detach().item())
            running_loss += loss_val
            epoch_loss += loss_val
            micro_count += 1
            epoch_steps += 1

            if step_idx % grad_accum == 0 or step_idx == len(loader):
                cur_lr = get_lr(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                torch.nn.utils.clip_grad_norm_(trainable_params, MAX_GRAD_NORM)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step == 1 or global_step % 10 == 0 or global_step == total_opt_steps:
                    avg = running_loss / max(1, micro_count)
                    peak_mb = torch.cuda.max_memory_allocated(0) / (1024 * 1024)
                    elapsed = time.perf_counter() - t_start
                    print(
                        f"Epoch {epoch}/{epochs} | Step {global_step:>3}/{total_opt_steps} | "
                        f"loss: {avg:.4f} | lr: {cur_lr:.2e} | peak VRAM: {peak_mb:.0f} MB | "
                        f"elapsed: {elapsed:.0f}s"
                    )
                    running_loss = 0.0
                    micro_count = 0

        print(f"--- Finished Epoch {epoch}/{epochs} | avg epoch loss: {epoch_loss / max(1, epoch_steps):.4f} ---")

    # Save updated LoRA adapter + tokenizer back to models/lora_qwen2.5-1.5b/
    print(f"\nSaving updated adapter -> {ADAPTER_DIR} ...")
    model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))
    total_time = time.perf_counter() - t_start
    print(f"DONE! Local fine-tuning finished in {total_time / 60:.1f} min -> {ADAPTER_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
