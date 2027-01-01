#!/usr/bin/env python3
"""
SRI-LANKA-GPT V2 — Maximum-Accuracy 4-Stage Training Pipeline for Google Colab (L4 / T4).

Architecture:
  - Base Model : unsloth/Qwen2.5-1.5B-Instruct (4-bit NF4, Apache 2.0, ~1.55 GB inference VRAM)
  - Adapter    : rsLoRA r=64, lora_alpha=128 across all 7 linear projections
                 (q/k/v/o/gate/up/down_proj = ~73.9M params, ~148 MB bfloat16 safetensors)
  - Stage 1    : Instruction-Preserving Curriculum CPT (1 epoch, lr=3e-5, cosine)
                 Curated provenance-tagged books (1x) + Wiki corpus (1x) +
                 Politics/Reference CPT (5x) + 10% interleaved ChatML instruction replay
  - Stage 2    : Master SFT (2 epochs, lr=1.2e-4, cosine, assistant-only loss)
                 Gold examples (2x) + Grammar-gated Wiki Q&A (1x) + 12% Alpaca replay
                 with validation split (150 items) & best eval_loss checkpoint selection
  - Stage 3    : Exact Stage-2-Referenced RPO / DPO Hallucination Suppression (1 epoch)
                 Precomputes Stage 2 reference log-probs (0 MB extra VRAM) and optimizes
                 DPO(beta=0.1) + 0.15 * NLL(chosen) over 579 hard-negative Sri Lanka pairs
  - Stage 4    : Full deterministic greedy eval on Eval v1 (50) + Eval v2 (150),
                 bfloat16 adapter export (~148 MB zip) & optional GGUF export.
"""

from __future__ import annotations

import glob
import hashlib
import inspect
import json
import math
import os
import random
import re
import shutil
import subprocess
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_DISABLED", "true")

REPO_URL = "https://github.com/Shimrith-Raj/SRI-LANKA-GPT.git"
REPO_DIR = Path(os.environ.get("SLGPT_REPO_DIR", "/content/SRI-LANKA-GPT"))
STAGED_DIR = Path(os.environ.get("SLGPT_STAGED_DIR", "/content/v2_staged"))
OUTPUT_DIR = Path(os.environ.get("SLGPT_OUTPUT_DIR", "/content/train_out_v2"))
LORA_OUT_DIR = Path(os.environ.get("SLGPT_LORA_OUT_DIR", "/content/lora_out_v2"))
ZIP_OUT_PATH = Path(os.environ.get("SLGPT_ZIP_OUT", "/content/lora_qwen2.5-1.5b_instruct_colab.zip"))
PARTS_DIR = Path(os.environ.get("SLGPT_PARTS_DIR", "/content/lora_parts"))
CHUNK_SIZE = 35 * 1024 * 1024  # 35 MB chunks for reliable browser download
DRIVE_DIR = Path("/content/drive/MyDrive/SRI-LANKA-GPT-V2")

BASE_MODEL = "unsloth/Qwen2.5-1.5B-Instruct"
MAX_SEQ_LENGTH = 2048
REPLAY_RATIO = 0.12
CPT_REPLAY_RATIO = 0.10
DPO_BETA = 0.10
RPO_NLL_WEIGHT = 0.15
DPO_LR = 1.5e-5
DPO_EPOCHS = 1
DPO_GRAD_ACCUM = 8
EXPORT_GGUF = os.environ.get("EXPORT_GGUF", "0") == "1"

SYSTEM_PROMPT = (
    "You are SRI-LANKA-GPT, a knowledgeable, accurate, and friendly expert on "
    "Sri Lanka — covering its history, geography, cuisine, culture, festivals, "
    "religions, UNESCO landmarks, wildlife, languages, society, economy, and "
    "governance. Answer clearly and directly from your knowledge without tool "
    "calling. When asked non-Sri-Lanka questions, answer helpfully and normally."
)

NEGATION_WORDS = {
    "not", "never", "no", "neither", "nor", "wasnt", "werent",
    "isnt", "arent", "didnt", "doesnt", "cannot", "cant",
}


def load_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _expand_alias(alias: str) -> List[str]:
    variants = [alias]
    no_comma = re.sub(r"(?<=\d),(?=\d{3}\b)", "", alias)
    if no_comma != alias:
        variants.append(no_comma)
    if "BCE" in alias:
        variants.append(alias.replace("BCE", "BC"))
    if "CE" in alias and "BCE" not in alias:
        variants.append(alias.replace("CE", "AD"))
    return list(dict.fromkeys(variants))


def _has_local_negation(answer_lower: str, match_start: int) -> bool:
    prefix = answer_lower[max(0, match_start - 48) : match_start]
    last_break = max(prefix.rfind("."), prefix.rfind("!"), prefix.rfind("?"), prefix.rfind(";"))
    if last_break != -1:
        prefix = prefix[last_break + 1 :]
    words = re.findall(r"[a-z]+", prefix.replace("'", ""))
    return any(w in NEGATION_WORDS for w in words[-5:])


def score_answer(item: dict, answer: str) -> dict:
    ans_l = answer.lower()
    ans_nocomma = re.sub(r"(?<=\d),(?=\d{3}\b)", "", ans_l)
    if item.get("required_concepts"):
        concept_groups = item["required_concepts"]
        check_neg = bool(item.get("check_negation", True))
        forbidden = [f.lower() for f in item.get("forbidden_concepts", [])]
    else:
        concept_groups = [[kw] for kw in item.get("expected_keywords", [])]
        check_neg = True
        forbidden = []

    forbidden_hits = [f for f in forbidden if f in ans_l]
    matched = 0
    for group in concept_groups:
        ok = False
        for raw_alias in group:
            for variant in _expand_alias(raw_alias):
                v_l = variant.lower()
                idx = ans_l.find(v_l)
                target = ans_l
                if idx == -1:
                    idx = ans_nocomma.find(v_l)
                    target = ans_nocomma
                if idx != -1 and not (check_neg and _has_local_negation(target, idx)):
                    ok = True
                    break
            if ok:
                break
        if ok:
            matched += 1

    total = len(concept_groups)
    concept_rate = 0.0 if forbidden_hits else (matched / total if total else 1.0)
    if forbidden_hits:
        strict_pass = False
    elif total <= 2:
        strict_pass = matched == total
    else:
        strict_pass = (matched / total) >= 0.66
    return {"strict_pass": strict_pass, "concept_rate": concept_rate, "forbidden_hits": forbidden_hits}


def build_sft_config(cls, base_kwargs: dict):
    valid = set(inspect.signature(cls.__init__).parameters.keys())
    cfg = dict(base_kwargs)
    if "max_seq_length" in valid:
        cfg["max_seq_length"] = MAX_SEQ_LENGTH
    elif "max_length" in valid:
        cfg["max_length"] = MAX_SEQ_LENGTH
    if "dataset_text_field" in valid:
        cfg["dataset_text_field"] = "text"
    if "dataset_num_proc" in valid:
        cfg["dataset_num_proc"] = 2
    if "packing" in valid:
        cfg["packing"] = False
    # Handle eval_strategy vs evaluation_strategy across TRL/Transformers versions
    if "eval_strategy" in cfg and "eval_strategy" not in valid and "evaluation_strategy" in valid:
        cfg["evaluation_strategy"] = cfg.pop("eval_strategy")
    return cls(**{k: v for k, v in cfg.items() if k in valid})


def build_sft_trainer(trainer_cls, model, tokenizer, train_dataset, eval_dataset, args):
    valid = set(inspect.signature(trainer_cls.__init__).parameters.keys())
    kw = dict(model=model, train_dataset=train_dataset, args=args)
    if eval_dataset is not None and "eval_dataset" in valid:
        kw["eval_dataset"] = eval_dataset
    if "processing_class" in valid:
        kw["processing_class"] = tokenizer
    elif "tokenizer" in valid:
        kw["tokenizer"] = tokenizer
    if "dataset_text_field" in valid:
        kw["dataset_text_field"] = "text"
    if "max_seq_length" in valid:
        kw["max_seq_length"] = MAX_SEQ_LENGTH
    if "dataset_num_proc" in valid:
        kw["dataset_num_proc"] = 2
    if "packing" in valid:
        kw["packing"] = False
    return trainer_cls(**kw)


def run_eval_pass(model, tokenizer, items: List[dict], label: str, max_new_tokens: int = 192) -> dict:
    from unsloth import FastLanguageModel
    import torch

    FastLanguageModel.for_inference(model)
    stop_ids = [tokenizer.eos_token_id]
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end != tokenizer.unk_token_id and im_end not in stop_ids:
        stop_ids.append(im_end)

    passed = 0
    concept_sum = 0.0
    by_pillar = defaultdict(lambda: [0, 0])
    by_cat = defaultdict(lambda: [0, 0])
    details = []

    with torch.inference_mode():
        for idx, it in enumerate(items, start=1):
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": it["question"]}]
            prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.05,
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.eos_token_id,
            )
            ans = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            sc = score_answer(it, ans)
            p = it["pillar"]
            c = it.get("category", "v1_core")
            by_pillar[p][1] += 1
            by_cat[c][1] += 1
            concept_sum += sc["concept_rate"]
            if sc["strict_pass"]:
                passed += 1
                by_pillar[p][0] += 1
                by_cat[c][0] += 1
            details.append({"id": it["id"], "pillar": p, "category": c, "q": it["question"], "a": ans, **sc})
            if idx % 25 == 0 or idx == len(items):
                print(f"  [{label}] {idx:>3}/{len(items)} | strict pass: {passed}/{idx} ({passed/idx*100:.1f}%)", flush=True)

    total = max(1, len(items))
    strict_pct = passed / total * 100.0
    concept_pct = concept_sum / total * 100.0
    print(f"\n>>> [{label}] STRICT PASS: {passed}/{len(items)} ({strict_pct:.1f}%) | CONCEPT HIT: {concept_pct:.1f}%", flush=True)
    for c, (ok, tot) in sorted(by_cat.items()):
        print(f"    Category {c:<22}: {ok:>3}/{tot:<3} ({ok/max(1,tot)*100:>5.1f}%)", flush=True)
    for p, (ok, tot) in sorted(by_pillar.items()):
        print(f"    Pillar   {p:<28}: {ok:>2}/{tot:<2} ({ok/max(1,tot)*100:>5.1f}%)", flush=True)
    return {
        "label": label,
        "strict_pass_pct": round(strict_pct, 2),
        "concept_hit_pct": round(concept_pct, 2),
        "passed": passed,
        "total": len(items),
        "items": details,
    }


def compute_response_logp(model, input_ids, prompt_len: int) -> Tuple[object, object]:
    """Return (sum_logp, mean_nll) over assistant response tokens via Unsloth fused CE loss."""
    labels = input_ids.clone()
    labels[:, :prompt_len] = -100
    n_resp = int((labels != -100).sum().item())
    out = model(input_ids=input_ids, labels=labels)
    mean_nll = out.loss
    sum_logp = -mean_nll * max(1, n_resp)
    return sum_logp, mean_nll


def run_stage3_rpo_dpo(model, tokenizer, dpo_rows: List[dict]) -> None:
    """
    Exact Stage-2-Referenced RPO/DPO (Llama-3 style: DPO + 0.15 * chosen NLL):
      1. Precompute exact Stage 2 reference sum log-probs under torch.no_grad() (0 extra VRAM).
      2. Optimize DPO + NLL anchor on the active r=64 LoRA adapter.
    """
    import bitsandbytes as bnb
    import torch
    import torch.nn.functional as F
    from unsloth import FastLanguageModel

    print(f"\n=== [5/7] Stage 3 — Stage-2-Referenced RPO/DPO ({len(dpo_rows)} pairs, beta={DPO_BETA}) ===", flush=True)
    encoded = []
    for row in dpo_rows:
        prompt_msgs = [
            {"role": "system", "content": row.get("system", SYSTEM_PROMPT)},
            {"role": "user", "content": row["prompt"]},
        ]
        prompt_txt = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        p_ids = tokenizer(prompt_txt, add_special_tokens=False)["input_ids"]
        c_ids = tokenizer(row["chosen"].strip() + "<|im_end|>", add_special_tokens=False)["input_ids"]
        r_ids = tokenizer(row["rejected"].strip() + "<|im_end|>", add_special_tokens=False)["input_ids"]
        if not c_ids or not r_ids:
            continue
        if len(p_ids) + max(len(c_ids), len(r_ids)) > 1024:
            continue
        encoded.append(
            {
                "prompt_len": len(p_ids),
                "chosen_ids": p_ids + c_ids,
                "rejected_ids": p_ids + r_ids,
            }
        )

    print(f"Tokenized {len(encoded)} DPO pairs. Precomputing Stage 2 reference log-probs...", flush=True)
    model.eval()
    t_ref = time.perf_counter()
    with torch.no_grad():
        for item in encoded:
            c_t = torch.tensor([item["chosen_ids"]], dtype=torch.long, device="cuda")
            r_t = torch.tensor([item["rejected_ids"]], dtype=torch.long, device="cuda")
            ref_c, _ = compute_response_logp(model, c_t, item["prompt_len"])
            ref_r, _ = compute_response_logp(model, r_t, item["prompt_len"])
            item["ref_chosen_logp"] = float(ref_c.item())
            item["ref_rejected_logp"] = float(ref_r.item())
    print(f"Precomputed Stage 2 reference log-probs in {time.perf_counter() - t_ref:.1f}s (0 MB extra VRAM).", flush=True)

    FastLanguageModel.for_training(model)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.AdamW8bit(trainable, lr=DPO_LR, weight_decay=0.01)

    steps_per_epoch = math.ceil(len(encoded) / DPO_GRAD_ACCUM)
    total_opt_steps = steps_per_epoch * DPO_EPOCHS
    warmup_steps = max(2, int(total_opt_steps * 0.10))

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return DPO_LR * float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return DPO_LR * max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    rng = random.Random(2026)
    global_step = 0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, DPO_EPOCHS + 1):
        rng.shuffle(encoded)
        acc_dpo = acc_nll = acc_margin = acc_pref = 0.0
        micro = 0
        for idx, item in enumerate(encoded, start=1):
            c_t = torch.tensor([item["chosen_ids"]], dtype=torch.long, device="cuda")
            r_t = torch.tensor([item["rejected_ids"]], dtype=torch.long, device="cuda")

            pi_c, c_nll = compute_response_logp(model, c_t, item["prompt_len"])
            pi_r, _ = compute_response_logp(model, r_t, item["prompt_len"])

            chosen_reward = DPO_BETA * (pi_c - item["ref_chosen_logp"])
            rejected_reward = DPO_BETA * (pi_r - item["ref_rejected_logp"])
            margin = chosen_reward - rejected_reward
            dpo_loss = -F.logsigmoid(margin)
            loss = (dpo_loss + RPO_NLL_WEIGHT * c_nll) / DPO_GRAD_ACCUM
            loss.backward()

            acc_dpo += float(dpo_loss.detach().item())
            acc_nll += float(c_nll.detach().item())
            acc_margin += float(margin.detach().item())
            acc_pref += 1.0 if float(margin.detach().item()) > 0.0 else 0.0
            micro += 1

            if idx % DPO_GRAD_ACCUM == 0 or idx == len(encoded):
                cur_lr = get_lr(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step == 1 or global_step % 15 == 0 or global_step == total_opt_steps:
                    print(
                        f"  DPO Epoch {epoch}/{DPO_EPOCHS} | Step {global_step:>3}/{total_opt_steps} | "
                        f"dpo_loss={acc_dpo/micro:.4f} | nll={acc_nll/micro:.4f} | "
                        f"margin={acc_margin/micro:+.3f} | pair_acc={acc_pref/micro*100:.1f}% | lr={cur_lr:.2e}",
                        flush=True,
                    )
                    acc_dpo = acc_nll = acc_margin = acc_pref = 0.0
                    micro = 0


def stage_files() -> None:
    print("=== [1/7] Cloning repo & staging V2 upgraded datasets ===", flush=True)
    if not REPO_DIR.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)], check=True)
    else:
        print(f"Using existing repo directory: {REPO_DIR}", flush=True)

    # Remove raw noisy 1681/1859 books file if present in cloned repo so curated provenance-tagged books are used
    raw_books = REPO_DIR / "data" / "cpt" / "sri_lanka_books.jsonl"
    if raw_books.exists() and (STAGED_DIR / "sri_lanka_books_curated.jsonl").exists():
        raw_books.unlink()
        print("  Replaced raw sri_lanka_books.jsonl with curated provenance-tagged edition.", flush=True)

    staged_map = [
        ("sri_lanka_books_curated.jsonl", REPO_DIR / "data/cpt/sri_lanka_books_curated.jsonl"),
        ("sri_lanka_politics_cpt.jsonl", REPO_DIR / "data/cpt/sri_lanka_politics_cpt.jsonl"),
        ("sri_lanka_sft_master.jsonl", REPO_DIR / "data/sft/sri_lanka_sft_master.jsonl"),
        ("sri_lanka_sft_val.jsonl", REPO_DIR / "data/sft/sri_lanka_sft_val.jsonl"),
        ("sri_lanka_dpo.jsonl", REPO_DIR / "data/sft/sri_lanka_dpo.jsonl"),
        ("sri_lanka_eval_v2.jsonl", REPO_DIR / "data/eval/sri_lanka_eval_v2.jsonl"),
    ]
    for fname, dst in staged_map:
        src = STAGED_DIR / fname
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            print(f"  Staged {src.name} -> {dst} ({dst.stat().st_size:,} bytes)", flush=True)
        elif not dst.exists():
            raise FileNotFoundError(f"Required V2 dataset missing: {dst} (and not in {src})")


def main() -> None:
    t0 = time.perf_counter()
    stage_files()

    print("\n=== [2/7] Loading Qwen2.5-1.5B-Instruct (4-bit) & r=64 rsLoRA ===", flush=True)
    # Import unsloth BEFORE trl/transformers/peft
    from unsloth import (
        FastLanguageModel,
        UnslothTrainer,
        UnslothTrainingArguments,
        is_bfloat16_supported,
    )
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    import torch
    from datasets import Dataset, concatenate_datasets, load_dataset
    from safetensors import safe_open
    from safetensors.torch import save_file
    from trl import SFTConfig, SFTTrainer

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bs, ga = (4, 2) if vram_gb >= 20 else (2, 4)
    use_bf16 = is_bfloat16_supported()
    print(f"CUDA: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB) | bf16={use_bf16} | bs={bs}, ga={ga}", flush=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=64,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=128,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
        use_rslora=True,
    )
    model.print_trainable_parameters()
    tokenizer = get_chat_template(tokenizer, chat_template="chatml")
    eos_token = tokenizer.eos_token

    # Quick 20-item pre-training baseline check (1 per pillar from v1 + 1 per pillar from v2)
    eval_v1 = load_jsonl(REPO_DIR / "data/eval/sri_lanka_eval.jsonl")
    eval_v2 = load_jsonl(REPO_DIR / "data/eval/sri_lanka_eval_v2.jsonl")
    sample_20 = eval_v1[::5][:10] + eval_v2[::15][:10]
    baseline_res = run_eval_pass(model, tokenizer, sample_20, label="BASELINE_INSTRUCT_SAMPLE20", max_new_tokens=160)

    # Load Master SFT + Val SFT + Alpaca replay upfront so Stage 1 CPT can interleave 10% ChatML replay
    master_rows = load_jsonl(REPO_DIR / "data/sft/sri_lanka_sft_master.jsonl")
    val_rows = load_jsonl(REPO_DIR / "data/sft/sri_lanka_sft_val.jsonl")

    sft_sl_texts: List[str] = []
    for r in master_rows:
        rendered = tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
        reps = 2 if r.get("priority") == "gold" else 1
        for _ in range(reps):
            sft_sl_texts.append(rendered)

    val_texts = [
        tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
        for r in val_rows
    ]

    n_replay = max(100, int(len(sft_sl_texts) * REPLAY_RATIO / max(1e-6, 1.0 - REPLAY_RATIO)))
    alpaca = load_dataset("yahma/alpaca-cleaned", split="train").shuffle(seed=42).select(range(n_replay))
    replay_texts: List[str] = []
    for row in alpaca:
        u = row["instruction"].strip()
        if row.get("input", "").strip():
            u += "\n\n" + row["input"].strip()
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": u},
            {"role": "assistant", "content": row["output"].strip()},
        ]
        replay_texts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))

    print("\n=== [3/7] Stage 1 — Instruction-Preserving Curriculum CPT (1 epoch, lr=3e-5) ===", flush=True)
    FastLanguageModel.for_training(model)
    cpt_texts: List[str] = []
    for fp in sorted(glob.glob(str(REPO_DIR / "data/cpt/*.jsonl"))):
        p = Path(fp)
        rows = load_jsonl(p)
        valid = [r["text"].strip() for r in rows if isinstance(r.get("text"), str) and r["text"].strip()]
        weight = 5 if p.name == "sri_lanka_politics_cpt.jsonl" else 1
        print(f"  CPT {p.name:<34}: {len(valid):>4} passages x {weight} = {len(valid) * weight:>4}", flush=True)
        for _ in range(weight):
            for txt in valid:
                cpt_texts.append(txt + eos_token)

    # Interleave 10% ChatML instruction replay directly into CPT to protect Instruct alignment
    n_cpt_replay = int(len(cpt_texts) * CPT_REPLAY_RATIO / max(1e-6, 1.0 - CPT_REPLAY_RATIO))
    replay_pool = list(replay_texts) + random.Random(42).sample(sft_sl_texts, min(len(sft_sl_texts), n_cpt_replay))
    random.Random(42).shuffle(replay_pool)
    cpt_replay_slice = replay_pool[:n_cpt_replay]
    print(f"  Interleaving {len(cpt_replay_slice)} ChatML replay items into Stage 1 CPT.", flush=True)
    cpt_texts.extend(cpt_replay_slice)
    random.Random(42).shuffle(cpt_texts)

    cpt_ds = Dataset.from_dict({"text": cpt_texts})
    cpt_trainer = UnslothTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=cpt_ds,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_num_proc=2,
        packing=True,
        args=UnslothTrainingArguments(
            output_dir=str(OUTPUT_DIR / "cpt_checkpoints"),
            per_device_train_batch_size=bs,
            gradient_accumulation_steps=ga,
            warmup_ratio=0.05,
            num_train_epochs=1,
            learning_rate=3e-5,
            fp16=not use_bf16,
            bf16=use_bf16,
            logging_steps=25,
            save_strategy="no",
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=42,
            report_to="none",
        ),
    )
    cpt_stats = cpt_trainer.train()
    print(f"Stage 1 CPT done! metrics={cpt_stats.metrics}", flush=True)

    print("\n=== [4/7] Stage 2 — Master SFT + 12% Alpaca Replay + Val Best-Checkpoint (2 epochs, lr=1.2e-4) ===", flush=True)
    combined_sft = concatenate_datasets([
        Dataset.from_dict({"text": sft_sl_texts}),
        Dataset.from_dict({"text": replay_texts}),
    ]).shuffle(seed=42)
    val_ds = Dataset.from_dict({"text": val_texts})
    print(f"Master SFT train rows: {len(combined_sft)} (SL={len(sft_sl_texts)}, Alpaca={len(replay_texts)}) | Val rows: {len(val_ds)}", flush=True)

    FastLanguageModel.for_training(model)
    from transformers import TrainerCallback

    class BestLoRACallback(TrainerCallback):
        """Snapshot trainable LoRA weights in CPU RAM (~148 MB) whenever eval_loss improves."""

        def __init__(self) -> None:
            self.best_loss = float("inf")
            self.best_step = 0
            self.best_state: Dict[str, object] = {}

        def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
            if not metrics or "eval_loss" not in metrics or model is None:
                return
            ev = float(metrics["eval_loss"])
            if ev < self.best_loss:
                self.best_loss = ev
                self.best_step = int(state.global_step)
                self.best_state = {
                    n: p.detach().cpu().clone()
                    for n, p in model.named_parameters()
                    if p.requires_grad
                }
                print(
                    f"  [BestLoRACallback] New best eval_loss={ev:.4f} at step {self.best_step} "
                    f"(snapshotted {len(self.best_state)} LoRA tensors in RAM).",
                    flush=True,
                )

        def restore_best(self, target_model) -> None:
            if not self.best_state:
                return
            with torch.no_grad():
                for n, p in target_model.named_parameters():
                    if n in self.best_state:
                        p.copy_(self.best_state[n].to(device=p.device, dtype=p.dtype))
            print(
                f"  [BestLoRACallback] Restored best Stage 2 LoRA weights from step {self.best_step} "
                f"(eval_loss={self.best_loss:.4f}).",
                flush=True,
            )

    best_cb = BestLoRACallback()
    sft_trainer = build_sft_trainer(
        SFTTrainer,
        model=model,
        tokenizer=tokenizer,
        train_dataset=combined_sft,
        eval_dataset=val_ds,
        args=build_sft_config(
            SFTConfig,
            dict(
                output_dir=str(OUTPUT_DIR / "sft_checkpoints"),
                per_device_train_batch_size=bs,
                gradient_accumulation_steps=ga,
                warmup_ratio=0.06,
                num_train_epochs=2,
                learning_rate=1.2e-4,
                fp16=not use_bf16,
                bf16=use_bf16,
                logging_steps=25,
                eval_strategy="steps",
                eval_steps=100,
                save_strategy="no",
                optim="adamw_8bit",
                weight_decay=0.01,
                lr_scheduler_type="cosine",
                seed=42,
                report_to="none",
            ),
        ),
    )
    sft_trainer.add_callback(best_cb)
    sft_trainer = train_on_responses_only(
        sft_trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    sft_stats = sft_trainer.train()
    best_cb.restore_best(model)
    print(f"Stage 2 Master SFT done (best eval_loss={best_cb.best_loss:.4f} @ step {best_cb.best_step})! metrics={sft_stats.metrics}", flush=True)

    # Stage 3: Exact Stage-2-Referenced RPO/DPO
    dpo_rows = load_jsonl(REPO_DIR / "data/sft/sri_lanka_dpo.jsonl")
    run_stage3_rpo_dpo(model, tokenizer, dpo_rows)

    print("\n=== [6/7] Full Greedy Evaluation: Eval v1 (50) + Eval v2 (150) ===", flush=True)
    v1_res = run_eval_pass(model, tokenizer, eval_v1, label="AFTER_V2_EVAL_V1_50")
    v2_res = run_eval_pass(model, tokenizer, eval_v2, label="AFTER_V2_EVAL_V2_150")

    print("\n=== [7/7] Saving bfloat16 r=64 LoRA Adapter (~148 MB) & Zip ===", flush=True)
    if LORA_OUT_DIR.exists():
        shutil.rmtree(LORA_OUT_DIR)
    LORA_OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(LORA_OUT_DIR))
    tokenizer.save_pretrained(str(LORA_OUT_DIR))

    st_path = LORA_OUT_DIR / "adapter_model.safetensors"
    orig_mb = st_path.stat().st_size / (1024 * 1024)
    tensors = {}
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {"format": "pt"}
        for k in f.keys():
            t = f.get_tensor(k)
            if t.is_floating_point() and t.dtype != torch.bfloat16:
                t = t.to(torch.bfloat16)
            tensors[k] = t
    save_file(tensors, str(st_path), metadata=metadata)
    new_mb = st_path.stat().st_size / (1024 * 1024)
    print(f"Saved bfloat16 adapter_model.safetensors: {orig_mb:.1f} MB -> {new_mb:.1f} MB", flush=True)

    summary_report = {
        "base_model": BASE_MODEL,
        "lora_r": 64,
        "lora_alpha": 128,
        "baseline_sample20": {k: v for k, v in baseline_res.items() if k != "items"},
        "eval_v1": {k: v for k, v in v1_res.items() if k != "items"},
        "eval_v2": {k: v for k, v in v2_res.items() if k != "items"},
    }
    (LORA_OUT_DIR / "eval_summary_v2.json").write_text(json.dumps(summary_report, indent=2), encoding="utf-8")

    if ZIP_OUT_PATH.exists():
        ZIP_OUT_PATH.unlink()
    with zipfile.ZipFile(ZIP_OUT_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(LORA_OUT_DIR.rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname=fp.relative_to(LORA_OUT_DIR))

    zip_mb = ZIP_OUT_PATH.stat().st_size / (1024 * 1024)
    zip_sha = sha256_file(ZIP_OUT_PATH)
    print(f"Zipped adapter -> {ZIP_OUT_PATH} ({zip_mb:.1f} MB | sha256={zip_sha})", flush=True)

    # Split zip into 35 MB chunks for reliable browser download
    if PARTS_DIR.exists():
        shutil.rmtree(PARTS_DIR)
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    parts_meta = []
    with ZIP_OUT_PATH.open("rb") as f:
        idx = 0
        while True:
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                break
            pname = f"part_{idx:03d}"
            (PARTS_DIR / pname).write_bytes(chunk)
            parts_meta.append({
                "name": pname,
                "bytes": len(chunk),
                "sha256": hashlib.sha256(chunk).hexdigest(),
            })
            idx += 1
    manifest = {
        "zip_name": ZIP_OUT_PATH.name,
        "total_bytes": ZIP_OUT_PATH.stat().st_size,
        "sha256": zip_sha,
        "parts": parts_meta,
    }
    (PARTS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Split zip into {len(parts_meta)} chunk(s) in {PARTS_DIR} (+ manifest.json)", flush=True)

    if Path("/content/drive/MyDrive").exists():
        DRIVE_DIR.mkdir(parents=True, exist_ok=True)
        dst = DRIVE_DIR / ZIP_OUT_PATH.name
        shutil.copy2(ZIP_OUT_PATH, dst)
        shutil.copy2(LORA_OUT_DIR / "eval_summary_v2.json", DRIVE_DIR / "eval_summary_v2.json")
        print(f"Copied to Google Drive -> {dst}", flush=True)

    if EXPORT_GGUF:
        export_base = "/content/gguf_export_v2"
        for qm in ("q4_k_m", "q8_0"):
            print(f"Exporting GGUF ({qm})...", flush=True)
            model.save_pretrained_gguf(export_base, tokenizer, quantization_method=qm)
            if Path("/content/drive/MyDrive").exists():
                for src in glob.glob(f"{export_base}*{qm}*.gguf") + glob.glob(f"{export_base}/*{qm}*.gguf"):
                    shutil.copy2(src, DRIVE_DIR / f"sri-lanka-gpt-v2-1.5b-instruct-{qm}.gguf")

    elapsed = (time.perf_counter() - t0) / 60.0
    print(
        f"\nALL_DONE in {elapsed:.1f} min! "
        f"Eval v1: {v1_res['strict_pass_pct']}% strict ({v1_res['concept_hit_pct']}% concept) | "
        f"Eval v2: {v2_res['strict_pass_pct']}% strict ({v2_res['concept_hit_pct']}% concept)",
        flush=True,
    )


if __name__ == "__main__":
    main()
