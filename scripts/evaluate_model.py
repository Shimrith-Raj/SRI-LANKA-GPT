#!/usr/bin/env python3
"""
Standalone deterministic, negation- & alias-aware evaluator for SRI-LANKA-GPT V2.

Evaluates any LoRA adapter (or base model) on:
  - Eval v1: data/eval/sri_lanka_eval.jsonl    (50 items, original benchmark)
  - Eval v2: data/eval/sri_lanka_eval_v2.jsonl (150 items: 100 core + 30 false-premise + 20 robustness)

Features:
  - Dynamically detects base_model_name_or_path from <adapter>/adapter_config.json
    (supports both new Qwen2.5-1.5B-Instruct and legacy Qwen2.5-1.5B backups!)
  - Pre-flight VRAM check with optional --allow-offload when another GPU app is running
  - Deterministic greedy decoding (do_sample=False) for reproducible apples-to-apples comparisons
  - Scoring from scripts/grading.py: normalised alias groups, 5-word negation window, forbidden claims
  - Exports timestamped JSON scorecards to data/eval/reports/eval_<tag>_<ts>.json
    and failed items to data/eval/reports/failures_<tag>.jsonl

Usage:
  python scripts/evaluate_model.py --tag instruct_r64_dpo
  python scripts/evaluate_model.py --mode base --base-model unsloth/Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit --tag base_instruct
  python scripts/evaluate_model.py --adapter models/lora_qwen2.5-1.5b --limit 10 --allow-offload --tag quick_check
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

from grading import score_answer, strip_think_tags

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parent.parent
EVAL_V1_PATH = ROOT / "data" / "eval" / "sri_lanka_eval.jsonl"
EVAL_V2_PATH = ROOT / "data" / "eval" / "sri_lanka_eval_v2.jsonl"
REPORTS_DIR = ROOT / "data" / "eval" / "reports"
DEFAULT_ADAPTER_DIR = ROOT / "models" / "lora_qwen2.5-1.5b"
DEFAULT_BASE_MODEL = "unsloth/Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit"

SYSTEM_PROMPT = (
    "You are SRI-LANKA-GPT, a knowledgeable, accurate, and friendly expert on "
    "Sri Lanka — covering its history, geography, cuisine, culture, festivals, "
    "religions, UNESCO landmarks, wildlife, languages, society, economy, and "
    "governance. Answer clearly and directly from your knowledge without tool "
    "calling. When asked non-Sri-Lanka questions, answer helpfully and normally."
)

def load_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def detect_base_model(adapter_dir: Optional[Path], override: Optional[str]) -> Tuple[str, str]:
    """Return (primary_base_id, fallback_base_id)."""
    if override:
        primary = override
    elif adapter_dir and (adapter_dir / "adapter_config.json").exists():
        cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
        primary = cfg.get("base_model_name_or_path") or DEFAULT_BASE_MODEL
    else:
        primary = DEFAULT_BASE_MODEL

    low = primary.lower()
    if "qwen3-4b-instruct-2507" in low:
        primary = "unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit"
        fallback = "Qwen/Qwen3-4B-Instruct-2507"
    elif "qwen3-4b" in low:
        primary = "unsloth/Qwen3-4B-unsloth-bnb-4bit"
        fallback = "Qwen/Qwen3-4B"
    elif "qwen3-1.7b" in low:
        primary = "unsloth/Qwen3-1.7B-unsloth-bnb-4bit"
        fallback = "Qwen/Qwen3-1.7B"
    elif "instruct" in low:
        fallback = "Qwen/Qwen2.5-1.5B-Instruct"
    else:
        fallback = "Qwen/Qwen2.5-1.5B"
    return primary, fallback


def format_generation_prompt(tokenizer, msgs: List[dict]) -> str:
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def load_model_and_tokenizer(
    primary_base: str,
    fallback_base: str,
    adapter_dir: Optional[Path],
    attach_adapter: bool,
    allow_offload: bool,
):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(0)
        free_mb = int(free_b / (1024 * 1024))
        total_mb = int(total_b / (1024 * 1024))
        gpu_name = torch.cuda.get_device_name(0)
        print(f"GPU: {gpu_name} | Free VRAM: {free_mb} / {total_mb} MiB", flush=True)
        if free_mb < 2100 and not allow_offload:
            print(
                "[WARN] Less than 2100 MiB VRAM is free (another GPU process like app.py on port 7860 may be running).\n"
                "       Close other GPU processes for full-speed evaluation, or pass --allow-offload to split GPU/CPU.",
                flush=True,
            )
        if free_mb >= 3500:
            gpu_budget = f"{min(3780, free_mb - 180)}MiB"
        elif allow_offload and free_mb < 2400:
            gpu_budget = f"{max(1100, free_mb - 350)}MiB"
        else:
            gpu_budget = f"{min(3400, max(1400, free_mb - 250))}MiB"
        max_memory = {0: gpu_budget, "cpu": "12GiB"}
        device_map = "auto"
        load_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        print("[WARN] CUDA not available — running on CPU.", flush=True)
        max_memory = None
        device_map = "cpu"
        load_dtype = torch.float32

    tok_src = str(adapter_dir) if (attach_adapter and adapter_dir and adapter_dir.exists()) else primary_base
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    if attach_adapter and adapter_dir:
        jinja_path = adapter_dir / "chat_template.jinja"
        if not getattr(tokenizer, "chat_template", None) and jinja_path.exists():
            tokenizer.chat_template = jinja_path.read_text(encoding="utf-8")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = None
    used_base = primary_base
    try:
        print(f"Loading base model: {primary_base} ...", flush=True)
        kw = {"device_map": device_map, "low_cpu_mem_usage": True, "use_kernels": False}
        if max_memory:
            kw["max_memory"] = max_memory
        try:
            base_model = AutoModelForCausalLM.from_pretrained(primary_base, dtype=load_dtype, **kw)
        except TypeError:
            base_model = AutoModelForCausalLM.from_pretrained(primary_base, torch_dtype=load_dtype, **kw)
    except Exception as exc:
        print(f"[WARN] Could not load {primary_base} ({exc}); falling back to {fallback_base}...", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=load_dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=True,
        )
        kw = {"quantization_config": bnb_cfg, "device_map": device_map, "low_cpu_mem_usage": True, "use_kernels": False}
        if max_memory:
            kw["max_memory"] = max_memory
        base_model = AutoModelForCausalLM.from_pretrained(fallback_base, **kw)
        used_base = fallback_base

    model = base_model
    if attach_adapter and adapter_dir and adapter_dir.exists():
        print(f"Attaching LoRA adapter: {adapter_dir} ...", flush=True)
        model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False)
        if torch.cuda.is_available():
            for p in model.parameters():
                if p.is_floating_point() and p.dtype != load_dtype:
                    p.data = p.data.to(load_dtype)
            torch.cuda.empty_cache()

    model.eval()
    return model, tokenizer, used_base


def run_benchmark(
    model,
    tokenizer,
    items: List[dict],
    label: str,
    disable_adapter: bool = False,
    max_new_tokens: int = 200,
) -> dict:
    import torch

    stop_ids = []
    if tokenizer.eos_token_id is not None:
        stop_ids.append(tokenizer.eos_token_id)
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end != tokenizer.unk_token_id and im_end not in stop_ids:
        stop_ids.append(im_end)

    target_device = next(model.parameters()).device
    if hasattr(model, "hf_device_map") and torch.cuda.is_available():
        embed_dev = (
            model.hf_device_map.get("base_model.model.model.embed_tokens")
            or model.hf_device_map.get("model.embed_tokens")
            or 0
        )
        if isinstance(embed_dev, int):
            target_device = torch.device(f"cuda:{embed_dev}")
        elif embed_dev != "disk":
            target_device = torch.device(embed_dev)

    t0 = time.perf_counter()
    results = []
    by_pillar = defaultdict(lambda: {"passed": 0, "total": 0, "concept_sum": 0.0})
    by_cat = defaultdict(lambda: {"passed": 0, "total": 0, "concept_sum": 0.0})

    ctx = model.disable_adapter() if (disable_adapter and hasattr(model, "disable_adapter")) else nullcontext()
    with torch.inference_mode(), ctx:
        for idx, it in enumerate(items, start=1):
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": it["question"]},
            ]
            prompt = format_generation_prompt(tokenizer, msgs)
            inputs = tokenizer(prompt, return_tensors="pt")
            inputs = {k: v.to(target_device) for k, v in inputs.items()}

            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.05,
                eos_token_id=stop_ids or tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
            ans = strip_think_tags(
                tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
            )
            sc = score_answer(it, ans)

            pillar = it["pillar"]
            cat = it.get("category", "v1_core")
            by_pillar[pillar]["total"] += 1
            by_pillar[pillar]["concept_sum"] += sc["concept_rate"]
            if sc["strict_pass"]:
                by_pillar[pillar]["passed"] += 1

            by_cat[cat]["total"] += 1
            by_cat[cat]["concept_sum"] += sc["concept_rate"]
            if sc["strict_pass"]:
                by_cat[cat]["passed"] += 1

            results.append(
                {
                    "id": it["id"],
                    "pillar": pillar,
                    "category": cat,
                    "question": it["question"],
                    "answer": ans,
                    "reference_answer": it["reference_answer"],
                    **sc,
                }
            )
            if idx % 10 == 0 or idx == len(items):
                pass_so_far = sum(1 for r in results if r["strict_pass"])
                print(
                    f"  [{label}] {idx:>3}/{len(items)} | strict pass: {pass_so_far}/{idx} "
                    f"({pass_so_far / idx * 100:.1f}%) | elapsed: {time.perf_counter() - t0:.0f}s",
                    flush=True,
                )

    total = len(results)
    strict_passed = sum(1 for r in results if r["strict_pass"])
    avg_concept = sum(r["concept_rate"] for r in results) / max(1, total) * 100.0
    strict_pct = strict_passed / max(1, total) * 100.0

    pillar_summary = {
        p: {
            "strict_pass_pct": round(d["passed"] / max(1, d["total"]) * 100.0, 1),
            "concept_hit_pct": round(d["concept_sum"] / max(1, d["total"]) * 100.0, 1),
            "passed": d["passed"],
            "total": d["total"],
        }
        for p, d in sorted(by_pillar.items())
    }
    cat_summary = {
        c: {
            "strict_pass_pct": round(d["passed"] / max(1, d["total"]) * 100.0, 1),
            "concept_hit_pct": round(d["concept_sum"] / max(1, d["total"]) * 100.0, 1),
            "passed": d["passed"],
            "total": d["total"],
        }
        for c, d in sorted(by_cat.items())
    }

    print(
        f"\n>>> [{label}] STRICT PASS: {strict_passed}/{total} ({strict_pct:.1f}%) "
        f"| CONCEPT HIT RATE: {avg_concept:.1f}%",
        flush=True,
    )
    for c, s in cat_summary.items():
        print(f"    Category {c:<22}: {s['passed']:>3}/{s['total']:<3} ({s['strict_pass_pct']:>5.1f}%) | concept={s['concept_hit_pct']:>5.1f}%")

    return {
        "label": label,
        "strict_passed": strict_passed,
        "total": total,
        "strict_pass_pct": round(strict_pct, 2),
        "concept_hit_pct": round(avg_concept, 2),
        "by_category": cat_summary,
        "by_pillar": pillar_summary,
        "items": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Deterministic SRI-LANKA-GPT V2 Evaluator")
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--mode", choices=["finetuned", "base", "both"], default="finetuned")
    parser.add_argument("--eval-set", choices=["v1", "v2", "both"], default="both")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap per eval set for quick smoke tests.")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--allow-offload", action="store_true")
    parser.add_argument("--tag", type=str, default="run")
    args = parser.parse_args()

    attach_adapter = args.mode in ("finetuned", "both")
    if attach_adapter and not args.adapter.exists():
        raise FileNotFoundError(
            f"Adapter directory not found: {args.adapter}. "
            "Pass --mode base to evaluate a base model, or --adapter <path>."
        )

    primary_base, fallback_base = detect_base_model(args.adapter if attach_adapter else None, args.base_model)
    model, tokenizer, used_base = load_model_and_tokenizer(
        primary_base, fallback_base, args.adapter if attach_adapter else None, attach_adapter, args.allow_offload
    )

    eval_sets = []
    if args.eval_set in ("v1", "both"):
        v1_items = load_jsonl(EVAL_V1_PATH)
        if args.limit:
            v1_items = v1_items[: args.limit]
        eval_sets.append(("eval_v1", v1_items))
    if args.eval_set in ("v2", "both"):
        v2_items = load_jsonl(EVAL_V2_PATH)
        if args.limit:
            v2_items = v2_items[: args.limit]
        eval_sets.append(("eval_v2", v2_items))

    run_modes = ["finetuned", "base"] if args.mode == "both" else [args.mode]
    report = {
        "tag": args.tag,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": used_base,
        "adapter": str(args.adapter) if attach_adapter else None,
        "limit": args.limit,
        "runs": {},
    }

    failures: List[dict] = []
    for m in run_modes:
        for ename, eitems in eval_sets:
            key = f"{m}__{ename}"
            res = run_benchmark(
                model,
                tokenizer,
                eitems,
                label=key,
                disable_adapter=(m == "base"),
                max_new_tokens=args.max_new_tokens,
            )
            report["runs"][key] = res
            if m == "finetuned":
                for it in res["items"]:
                    if not it["strict_pass"]:
                        failures.append({"eval_set": ename, **it})

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_json = REPORTS_DIR / f"eval_{args.tag}_{ts}.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full scorecard -> {out_json}", flush=True)

    if failures:
        fail_path = REPORTS_DIR / f"failures_{args.tag}.jsonl"
        with fail_path.open("w", encoding="utf-8") as f:
            for row in failures:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Exported {len(failures)} failed items -> {fail_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
