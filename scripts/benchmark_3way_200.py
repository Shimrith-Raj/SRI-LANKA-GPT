#!/usr/bin/env python3
"""
Head-to-Head 200-Question Deterministic Benchmark:
  1. Base Qwen           : unsloth/Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit (adapter disabled)
  2. SRI-LANKA-GPT V1    : unsloth/Qwen2.5-1.5B-unsloth-bnb-4bit + shimmyyyyyyy/SRI-LANKA-GPT-1.5B-LoRA
  3. SRI-LANKA-GPT V2    : unsloth/Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit + models/lora_qwen2.5-1.5b

Runs all three models on the exact same 200 held-out questions
(50 Eval v1 + 150 Eval v2), identical system prompt, greedy decoding
(do_sample=False, repetition_penalty=1.05, max_new_tokens=192), and
identical scoring logic imported directly from scripts/evaluate_model.py.

Uses length-sorted, left-padded batched generation with automatic OOM fallback
(16 -> 8 -> 4 -> 1) and incremental JSON checkpointing after each model pass.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_model import (  # noqa: E402
    EVAL_V1_PATH,
    EVAL_V2_PATH,
    REPORTS_DIR,
    SYSTEM_PROMPT,
    load_jsonl,
    score_answer,
)

V2_BASE_ID = "unsloth/Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit"
V2_ADAPTER_DIR = ROOT / "models" / "lora_qwen2.5-1.5b"
V1_BASE_ID = "unsloth/Qwen2.5-1.5B-unsloth-bnb-4bit"
V1_ADAPTER_REPO = "shimmyyyyyyy/SRI-LANKA-GPT-1.5B-LoRA"
OUT_JSON = REPORTS_DIR / "eval_3way_200_qwen_v1_v2.json"

MAX_NEW_TOKENS = 192
REPETITION_PENALTY = 1.05
DEFAULT_BATCH_SIZE = 16


def load_all_200_items() -> List[dict]:
    v1_raw = load_jsonl(EVAL_V1_PATH)
    v2_raw = load_jsonl(EVAL_V2_PATH)
    items: List[dict] = []
    for it in v1_raw:
        row = dict(it)
        row["eval_set"] = "eval_v1"
        row["category"] = "v1_core"
        items.append(row)
    for it in v2_raw:
        row = dict(it)
        row["eval_set"] = "eval_v2"
        row["category"] = it.get("category", "core_factual")
        items.append(row)
    return items


def aggregate_metrics(results: List[dict]) -> dict:
    def summarize_subset(subset: List[dict]) -> dict:
        tot = len(subset)
        passed = sum(1 for r in subset if r["strict_pass"])
        concept_sum = sum(r["concept_rate"] for r in subset)
        return {
            "passed": passed,
            "total": tot,
            "strict_pass_pct": round(passed / max(1, tot) * 100.0, 2),
            "concept_hit_pct": round(concept_sum / max(1, tot) * 100.0, 2),
        }

    by_eval = defaultdict(list)
    by_cat = defaultdict(list)
    by_pillar = defaultdict(list)
    by_pillar_v1 = defaultdict(list)
    by_pillar_v2 = defaultdict(list)

    for r in results:
        by_eval[r["eval_set"]].append(r)
        by_cat[r["category"]].append(r)
        by_pillar[r["pillar"]].append(r)
        if r["eval_set"] == "eval_v1":
            by_pillar_v1[r["pillar"]].append(r)
        else:
            by_pillar_v2[r["pillar"]].append(r)

    return {
        "combined_200": summarize_subset(results),
        "by_eval_set": {k: summarize_subset(v) for k, v in sorted(by_eval.items())},
        "by_category": {k: summarize_subset(v) for k, v in sorted(by_cat.items())},
        "by_pillar": {k: summarize_subset(v) for k, v in sorted(by_pillar.items())},
        "by_pillar_eval_v1": {k: summarize_subset(v) for k, v in sorted(by_pillar_v1.items())},
        "by_pillar_eval_v2": {k: summarize_subset(v) for k, v in sorted(by_pillar_v2.items())},
    }


def compute_comparisons(models_data: Dict[str, dict], items: List[dict]) -> dict:
    keys = ["qwen_base", "v1_round4", "v2_instruct_r64_dpo"]
    if not all(k in models_data for k in keys):
        return {}

    def delta_block(m_from: str, m_to: str) -> dict:
        s_from = models_data[m_from]["summary"]
        s_to = models_data[m_to]["summary"]

        def d(a: dict, b: dict) -> dict:
            return {
                "passed_delta": b["passed"] - a["passed"],
                "strict_pass_pts": round(b["strict_pass_pct"] - a["strict_pass_pct"], 2),
                "concept_hit_pts": round(b["concept_hit_pct"] - a["concept_hit_pct"], 2),
            }

        cat_deltas = {}
        for cat in sorted(s_to["by_category"].keys()):
            cat_deltas[cat] = d(s_from["by_category"][cat], s_to["by_category"][cat])

        eval_deltas = {}
        for es in sorted(s_to["by_eval_set"].keys()):
            eval_deltas[es] = d(s_from["by_eval_set"][es], s_to["by_eval_set"][es])

        pillar_deltas = {}
        for p in sorted(s_to["by_pillar"].keys()):
            pillar_deltas[p] = d(s_from["by_pillar"][p], s_to["by_pillar"][p])

        return {
            "combined_200": d(s_from["combined_200"], s_to["combined_200"]),
            "by_eval_set": eval_deltas,
            "by_category": cat_deltas,
            "by_pillar": pillar_deltas,
        }

    # Question-level win/loss/tie transitions
    pass_map = {
        k: {r["id"]: bool(r["strict_pass"]) for r in models_data[k]["items"]}
        for k in keys
    }
    patterns = defaultdict(int)
    v2_unique_wins = []
    v1_unique_wins = []
    qwen_unique_wins = []
    v1_forgot_v2_recovered = []
    all_three_pass = []
    all_three_fail = []

    for it in items:
        qid = it["id"]
        q_ok = pass_map["qwen_base"][qid]
        v1_ok = pass_map["v1_round4"][qid]
        v2_ok = pass_map["v2_instruct_r64_dpo"][qid]
        pat = f"Q{int(q_ok)}_V1{int(v1_ok)}_V2{int(v2_ok)}"
        patterns[pat] += 1
        if v2_ok and not q_ok and not v1_ok:
            v2_unique_wins.append(qid)
        elif v1_ok and not q_ok and not v2_ok:
            v1_unique_wins.append(qid)
        elif q_ok and not v1_ok and not v2_ok:
            qwen_unique_wins.append(qid)
        elif q_ok and not v1_ok and v2_ok:
            v1_forgot_v2_recovered.append(qid)
        elif q_ok and v1_ok and v2_ok:
            all_three_pass.append(qid)
        elif not q_ok and not v1_ok and not v2_ok:
            all_three_fail.append(qid)

    return {
        "deltas": {
            "qwen_to_v1": delta_block("qwen_base", "v1_round4"),
            "v1_to_v2": delta_block("v1_round4", "v2_instruct_r64_dpo"),
            "qwen_to_v2": delta_block("qwen_base", "v2_instruct_r64_dpo"),
        },
        "transitions": {
            "pattern_counts": dict(sorted(patterns.items())),
            "v2_unique_wins_count": len(v2_unique_wins),
            "v1_unique_wins_count": len(v1_unique_wins),
            "qwen_unique_wins_count": len(qwen_unique_wins),
            "v1_forgot_v2_recovered_count": len(v1_forgot_v2_recovered),
            "all_three_pass_count": len(all_three_pass),
            "all_three_fail_count": len(all_three_fail),
            "v2_unique_win_ids": v2_unique_wins,
            "v1_forgot_v2_recovered_ids": v1_forgot_v2_recovered,
            "v1_unique_win_ids": v1_unique_wins,
            "qwen_unique_win_ids": qwen_unique_wins,
        },
    }


def save_report(report: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def get_stop_ids(tokenizer) -> List[int]:
    stop_ids = []
    if tokenizer.eos_token_id is not None:
        stop_ids.append(tokenizer.eos_token_id)
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end != tokenizer.unk_token_id and im_end not in stop_ids:
        stop_ids.append(im_end)
    return stop_ids


def get_embed_device(model):
    import torch

    if not torch.cuda.is_available():
        return torch.device("cpu")
    target_device = next(model.parameters()).device
    if hasattr(model, "hf_device_map"):
        embed_dev = (
            model.hf_device_map.get("base_model.model.model.embed_tokens")
            or model.hf_device_map.get("model.embed_tokens")
            or 0
        )
        if isinstance(embed_dev, int):
            target_device = torch.device(f"cuda:{embed_dev}")
        elif embed_dev != "disk":
            target_device = torch.device(embed_dev)
    return target_device


def run_batched_eval(
    model,
    tokenizer,
    items: List[dict],
    label: str,
    disable_adapter: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Tuple[dict, float, int]:
    import torch

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        if "<|endoftext|>" in tokenizer.get_vocab():
            tokenizer.pad_token = "<|endoftext|>"
        else:
            tokenizer.pad_token = tokenizer.eos_token

    stop_ids = get_stop_ids(tokenizer)
    target_device = get_embed_device(model)

    prompts = []
    for it in items:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": it["question"]},
        ]
        prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    lengths = [len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    sorted_indices = sorted(range(len(items)), key=lambda i: lengths[i])

    answers_by_idx: Dict[int, str] = {}
    t0 = time.perf_counter()
    pos = 0
    cur_bs = batch_size
    batch_count = 0
    n_total = len(items)

    print(
        f"\n=== [{label}] Starting 200-question batched greedy eval "
        f"(initial bs={cur_bs}, max_new_tokens={MAX_NEW_TOKENS}, rep_pen={REPETITION_PENALTY}, stop_ids={stop_ids}) ===",
        flush=True,
    )

    ctx = model.disable_adapter() if (disable_adapter and hasattr(model, "disable_adapter")) else nullcontext()
    with torch.inference_mode(), ctx:
        while pos < n_total:
            chunk_indices = sorted_indices[pos : pos + cur_bs]
            chunk_prompts = [prompts[i] for i in chunk_indices]
            try:
                batch_inputs = tokenizer(
                    chunk_prompts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                )
                batch_inputs = {k: v.to(target_device) for k, v in batch_inputs.items()}
                input_len = batch_inputs["input_ids"].shape[1]

                out = model.generate(
                    **batch_inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    repetition_penalty=REPETITION_PENALTY,
                    eos_token_id=stop_ids or tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )
                for row_i, orig_i in enumerate(chunk_indices):
                    gen_ids = out[row_i][input_len:]
                    ans = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                    answers_by_idx[orig_i] = ans

                del batch_inputs, out
                pos += len(chunk_indices)
                batch_count += 1

                if batch_count % 2 == 0 or pos >= n_total:
                    done = pos
                    pass_so_far = sum(
                        1
                        for i in sorted_indices[:done]
                        if score_answer(items[i], answers_by_idx[i])["strict_pass"]
                    )
                    elapsed = time.perf_counter() - t0
                    print(
                        f"  [{label}] {done:>3}/{n_total} | strict pass: {pass_so_far:>3}/{done} "
                        f"({pass_so_far / done * 100:>5.1f}%) | bs={cur_bs} | elapsed={elapsed:.1f}s",
                        flush=True,
                    )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                gc.collect()
                if cur_bs <= 1:
                    raise
                next_bs = max(1, cur_bs // 2)
                print(f"  [WARN] CUDA OOM at bs={cur_bs} — falling back to bs={next_bs}", flush=True)
                cur_bs = next_bs

    elapsed_total = time.perf_counter() - t0
    results = []
    for i, it in enumerate(items):
        ans = answers_by_idx[i]
        sc = score_answer(it, ans)
        results.append(
            {
                "id": it["id"],
                "eval_set": it["eval_set"],
                "pillar": it["pillar"],
                "category": it["category"],
                "question": it["question"],
                "answer": ans,
                "reference_answer": it["reference_answer"],
                **sc,
            }
        )

    summary = aggregate_metrics(results)
    c200 = summary["combined_200"]
    ev1 = summary["by_eval_set"]["eval_v1"]
    ev2 = summary["by_eval_set"]["eval_v2"]
    print(
        f"\n>>> [{label}] DONE in {elapsed_total:.1f}s | "
        f"COMBINED 200: {c200['passed']}/200 ({c200['strict_pass_pct']:.2f}% strict, {c200['concept_hit_pct']:.2f}% concept) | "
        f"Eval v1: {ev1['passed']}/50 ({ev1['strict_pass_pct']:.1f}%) | "
        f"Eval v2: {ev2['passed']}/150 ({ev2['strict_pass_pct']:.1f}%)",
        flush=True,
    )
    for cat, s in summary["by_category"].items():
        print(
            f"    Category {cat:<22}: {s['passed']:>3}/{s['total']:<3} "
            f"({s['strict_pass_pct']:>5.1f}% strict | {s['concept_hit_pct']:>5.1f}% concept)",
            flush=True,
        )
    return {"label": label, "elapsed_sec": round(elapsed_total, 2), "summary": summary, "items": results}, elapsed_total, cur_bs


def load_base_and_adapter(base_id: str, adapter_src: str, normalize_crlf: bool = False):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    free_b, total_b = torch.cuda.mem_get_info(0)
    free_mb = int(free_b / (1024 * 1024))
    total_mb = int(total_b / (1024 * 1024))
    load_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(
        f"\nLoading base={base_id} | adapter={adapter_src} | dtype={load_dtype} | Free VRAM: {free_mb}/{total_mb} MiB",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(adapter_src)
    jinja_path = Path(adapter_src) / "chat_template.jinja"
    if not getattr(tokenizer, "chat_template", None) and jinja_path.exists():
        tokenizer.chat_template = jinja_path.read_text(encoding="utf-8")
    if normalize_crlf and getattr(tokenizer, "chat_template", None):
        tokenizer.chat_template = tokenizer.chat_template.replace("\r\n", "\n")
    if tokenizer.pad_token is None:
        if "<|endoftext|>" in tokenizer.get_vocab():
            tokenizer.pad_token = "<|endoftext|>"
        else:
            tokenizer.pad_token = tokenizer.eos_token

    max_memory = {0: "3600MiB", "cpu": "12GiB"}
    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            base_id,
            dtype=load_dtype,
            device_map="auto",
            max_memory=max_memory,
            low_cpu_mem_usage=True,
            use_kernels=False,
        )
    except TypeError:
        base_model = AutoModelForCausalLM.from_pretrained(
            base_id,
            torch_dtype=load_dtype,
            device_map="auto",
            max_memory=max_memory,
            low_cpu_mem_usage=True,
            use_kernels=False,
        )

    model = PeftModel.from_pretrained(base_model, adapter_src, is_trainable=False)
    cast_count = 0
    for p in model.parameters():
        if p.is_floating_point() and p.dtype != load_dtype:
            p.data = p.data.to(load_dtype)
            cast_count += 1
    model.eval()
    torch.cuda.empty_cache()

    alloc_mb = int(torch.cuda.memory_allocated(0) / (1024 * 1024))
    print(f"Loaded {adapter_src} (cast {cast_count} params to {load_dtype}) | GPU allocated: {alloc_mb} MiB", flush=True)
    return base_model, model, tokenizer


def print_final_scoreboard(report: dict) -> None:
    models = report["models"]
    comp = report.get("comparisons", {})
    print("\n" + "=" * 96)
    print("FINAL 200-QUESTION 3-WAY SCOREBOARD (Qwen2.5-1.5B-Instruct vs V1 Round 4 vs V2 r=64+DPO)")
    print("=" * 96)
    print(f"{'Model':<26} {'Combined 200':>16} {'Eval v1 (50)':>14} {'Eval v2 (150)':>15} {'Concept 200':>13}")
    print("-" * 96)
    for k, label in [
        ("qwen_base", "Base Qwen2.5-1.5B-Instruct"),
        ("v1_round4", "SRI-LANKA-GPT V1 (Rd 4)"),
        ("v2_instruct_r64_dpo", "SRI-LANKA-GPT V2 (r64+DPO)"),
    ]:
        s = models[k]["summary"]
        c = s["combined_200"]
        e1 = s["by_eval_set"]["eval_v1"]
        e2 = s["by_eval_set"]["eval_v2"]
        print(
            f"{label:<26} {c['passed']:>3}/200 ({c['strict_pass_pct']:>5.1f}%) "
            f"{e1['passed']:>2}/50 ({e1['strict_pass_pct']:>5.1f}%) "
            f"{e2['passed']:>3}/150 ({e2['strict_pass_pct']:>5.1f}%) "
            f"{c['concept_hit_pct']:>11.2f}%"
        )

    if comp:
        print("-" * 96)
        print("IMPROVEMENT DELTAS (Strict Pass Percentage Points / Items):")
        for dkey, dlabel in [
            ("qwen_to_v1", "Qwen -> V1"),
            ("v1_to_v2", "V1   -> V2"),
            ("qwen_to_v2", "Qwen -> V2"),
        ]:
            dc = comp["deltas"][dkey]["combined_200"]
            de1 = comp["deltas"][dkey]["by_eval_set"]["eval_v1"]
            de2 = comp["deltas"][dkey]["by_eval_set"]["eval_v2"]
            print(
                f"  {dlabel:<12} | Combined: {dc['passed_delta']:+3d} ({dc['strict_pass_pts']:+5.2f} pts, concept {dc['concept_hit_pts']:+5.2f} pts) "
                f"| v1: {de1['passed_delta']:+3d} ({de1['strict_pass_pts']:+5.1f} pts) "
                f"| v2: {de2['passed_delta']:+3d} ({de2['strict_pass_pts']:+5.1f} pts)"
            )
        tr = comp["transitions"]
        print("-" * 96)
        print(
            f"Question Transitions: V2-only wins={tr['v2_unique_wins_count']} | "
            f"V1-only wins={tr['v1_unique_wins_count']} | Qwen-only wins={tr['qwen_unique_wins_count']} | "
            f"V1 forgot & V2 recovered={tr['v1_forgot_v2_recovered_count']} | "
            f"All-3 pass={tr['all_three_pass_count']} | All-3 fail={tr['all_three_fail_count']}"
        )
    print("=" * 96)


def main() -> int:
    import torch

    t_start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this benchmark.")

    items = load_all_200_items()
    print(f"Loaded {len(items)} questions (eval_v1=50, eval_v2=150) on {torch.cuda.get_device_name(0)}.", flush=True)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "decode_config": {
            "do_sample": False,
            "max_new_tokens": MAX_NEW_TOKENS,
            "repetition_penalty": REPETITION_PENALTY,
            "system_prompt": SYSTEM_PROMPT,
            "initial_batch_size": DEFAULT_BATCH_SIZE,
        },
        "models": {},
    }

    # --- Pass A (V2) & Pass B (Base Qwen Instruct) ---
    base_model, model, tokenizer = load_base_and_adapter(
        base_id=V2_BASE_ID,
        adapter_src=str(V2_ADAPTER_DIR),
        normalize_crlf=False,
    )
    v2_res, _, used_bs_v2 = run_batched_eval(
        model, tokenizer, items, label="v2_instruct_r64_dpo", disable_adapter=False, batch_size=DEFAULT_BATCH_SIZE
    )
    v2_res["base_model"] = V2_BASE_ID
    v2_res["adapter"] = str(V2_ADAPTER_DIR)
    v2_res["final_batch_size"] = used_bs_v2
    report["models"]["v2_instruct_r64_dpo"] = v2_res
    save_report(report)
    print(f"Saved checkpoint (V2) -> {OUT_JSON}", flush=True)

    qwen_res, _, used_bs_q = run_batched_eval(
        model, tokenizer, items, label="qwen_base", disable_adapter=True, batch_size=used_bs_v2
    )
    qwen_res["base_model"] = V2_BASE_ID
    qwen_res["adapter"] = None
    qwen_res["final_batch_size"] = used_bs_q
    report["models"]["qwen_base"] = qwen_res
    save_report(report)
    print(f"Saved checkpoint (V2 + Qwen Base) -> {OUT_JSON}", flush=True)

    del model, base_model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    # --- Pass C (V1 Round 4 from Hugging Face Hub) ---
    base_model, model, tokenizer = load_base_and_adapter(
        base_id=V1_BASE_ID,
        adapter_src=V1_ADAPTER_REPO,
        normalize_crlf=True,
    )
    v1_res, _, used_bs_v1 = run_batched_eval(
        model, tokenizer, items, label="v1_round4", disable_adapter=False, batch_size=DEFAULT_BATCH_SIZE
    )
    v1_res["base_model"] = V1_BASE_ID
    v1_res["adapter"] = V1_ADAPTER_REPO
    v1_res["final_batch_size"] = used_bs_v1
    report["models"]["v1_round4"] = v1_res

    del model, base_model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    report["comparisons"] = compute_comparisons(report["models"], items)
    report["total_elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    save_report(report)

    print_final_scoreboard(report)
    print(f"\nSaved full 3-way 200-question report -> {OUT_JSON} (total {report['total_elapsed_sec']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
