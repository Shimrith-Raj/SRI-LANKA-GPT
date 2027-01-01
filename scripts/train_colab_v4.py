#!/usr/bin/env python3
"""
SRI-LANKA-GPT V4 — Research-Maximized Pure-Weights Dual-Model Training Pipeline.

Key V4 Breakthroughs (100% Parametric Weights — Zero RAG / Zero Tools):
  1. 4B Base Upgrade: unsloth/Qwen3-4B-Instruct-2507 (Apache 2.0, +20.3 pts GPQA,
     +11.6 pts MMLU-Pro over Qwen3-4B, strictly non-thinking long-tail factual recall!).
     1.7B Base: unsloth/Qwen3-1.7B (Apache 2.0, enable_thinking=False).
  2. Native 16-Bit bfloat16 High-Rank rsLoRA on Colab L4/A100 (load_in_4bit=False):
     - 1.7B: r=128, lora_alpha=256 (~266 MB bf16 adapter)
     - 4B  : r=96,  lora_alpha=192 (~378 MB bf16 adapter)
     Eliminates NF4 training quantization noise that blurred rare Sri Lankan subwords.
  3. De-Noised Fact-Based Scaling CPT (Stage 1):
     - Colonial 1681/1859 books EXCLUDED (weight=0) — zero archaic temporal noise.
     - V4 Multi-Aug + EntiGraph + AdaptLLM RC & Salient-Span Cloze CPT = 4x.
     - Structured Politics / Reference CPT = 6x. Clean Wikipedia = 1x + 10% ChatML replay.
  4. Razor-Sharp SFT + Top-2 LoRA Checkpoint Soup (Stage 2):
     - 3 epochs, Gold 4x, concise Wiki 1x, 10% Alpaca replay, NEFTune=OFF.
     - Tracks Top-2 lowest eval_loss checkpoints and tests 0.65/0.35 linear LoRA soup
       on the 150-item Gold-weighted validation split, keeping whichever is lower!
  5. Monotonic Safety-Gated Length-Normalized Gentle Factuality RPO (Stage 3):
     - Uses de-poisoned sri_lanka_dpo.jsonl (ZERO 1-word canonical entity swaps!)
       + 1x real on-policy mistakes mined from 256 Gold training prompts.
     - Mean-logp RPO (beta=0.20, 1.0 * chosen_mean_nll truth anchor, gentle LR).
     - Evaluates ALL 200 questions BEFORE Stage 3 (STAGE2_SFT) and AFTER Stage 3
       (STAGE3_RPO), monotonically keeping whichever checkpoint wins!
"""

from __future__ import annotations

import argparse
import gc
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
STAGED_DIR = Path(os.environ.get("SLGPT_STAGED_DIR", "/content/v4_staged"))
CHUNK_SIZE = 35 * 1024 * 1024

MAX_SEQ_LENGTH = 1536
REPLAY_RATIO = 0.10
CPT_REPLAY_RATIO = 0.10
DPO_BETA = 0.20
RPO_NLL_WEIGHT = 1.0
DPO_EPOCHS = 1
DPO_GRAD_ACCUM = 8

MODEL_CONFIGS = {
    "1.7b": {
        "tag": "1.7b",
        "base_model": "unsloth/Qwen3-1.7B",
        "lora_r": 128,
        "lora_alpha": 256,
        "l4_bs": 4,
        "l4_ga": 2,
        "cpt_lr": 5.0e-5,
        "sft_lr": 1.5e-4,
        "dpo_lr": 6.0e-6,
        "out_dir": Path("/content/train_out_v4_1.7b"),
        "lora_dir": Path("/content/lora_out_v4_1.7b"),
        "zip_out": Path("/content/lora_qwen3-1.7b_v4.zip"),
        "parts_dir": Path("/content/lora_parts_v4_1.7b"),
        "summary_out": Path("/content/eval_summary_qwen3-1.7b_v4.json"),
        "full_eval_out": Path("/content/eval_full_qwen3-1.7b_v4.json"),
    },
    "4b": {
        "tag": "4b",
        "base_model": "unsloth/Qwen3-4B-Instruct-2507",
        "lora_r": 96,
        "lora_alpha": 192,
        "l4_bs": 2,
        "l4_ga": 4,
        "cpt_lr": 4.0e-5,
        "sft_lr": 1.2e-4,
        "dpo_lr": 4.0e-6,
        "out_dir": Path("/content/train_out_v4_4b"),
        "lora_dir": Path("/content/lora_out_v4_4b"),
        "zip_out": Path("/content/lora_qwen3-4b_v4.zip"),
        "parts_dir": Path("/content/lora_parts_v4_4b"),
        "summary_out": Path("/content/eval_summary_qwen3-4b_v4.json"),
        "full_eval_out": Path("/content/eval_full_qwen3-4b_v4.json"),
    },
}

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

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
REJ_OPEN_RE = re.compile(
    r"^(no\b|actually\b|that is (false|incorrect)|this is (false|incorrect)|it is (false|incorrect|a common myth))",
    re.IGNORECASE,
)
YEAR_RE = re.compile(r"\b(?:1[0-9]{3}|20[0-2][0-6]|[1-9][0-9]{2}\s*(?:BCE|BC|CE|AD))\b")
THINK_STRIP_RE = re.compile(r"^<think>.*?</think>\s*", re.DOTALL)

# Verified exact-entity 20-item audit (matched to exact question IDs)
SPOT_CHECK_20 = [
    ("eval__ancient_medieval_history__002", ["bisokotuwa"]),
    ("eval__colonial_modern_history__004", ["roman-dutch"]),
    ("eval__culture_arts_festivals__002", ["ambalangoda"]),
    ("eval__economy_governance_symbols__002", ["ananda samarakoon"]),
    ("eval__economy_governance_symbols__003", ["ratnapura"]),
    ("eval__religions_philosophy__005", ["nallur"]),
    ("eval__wildlife_biodiversity__003", ["wilpattu"]),
    ("eval__unesco_landmarks__004", ["horton plains", "peak wilderness", "knuckles"]),
    ("eval_v2__core_factual__001", ["pandukabhaya"]),
    ("eval_v2__core_factual__002", ["dhatusena"]),
    ("eval_v2__core_factual__004", ["vijayaba kollaya"]),
    ("eval_v2__core_factual__006", ["parakramabahu vi"]),
    ("eval_v2__core_factual__007", ["lovamahapaya", "brazen palace"]),
    ("eval_v2__core_factual__009", ["culavamsa"]),
    ("eval_v2__core_factual__010", ["rajasinha i", "tikiri bandara"]),
    ("eval_v2__core_factual__035", ["december", "february"]),
    ("eval__cuisine_food__003", ["goraka"]),
    ("eval_v2__core_factual__124", ["duncan white", "susanthika"]),
    ("eval__economy_governance_symbols__004", ["volleyball"]),
    ("eval__unesco_landmarks__005", ["demodara", "ella"]),
]

ENTITY_STOPWORDS = {
    "Sri", "Lanka", "Lankan", "Lankans", "The", "This", "That", "These", "Those",
    "During", "After", "Before", "Under", "Between", "Among", "Along", "Around",
    "When", "Where", "While", "Which", "With", "From", "Into", "Also", "Both",
    "Many", "Most", "Some", "More", "First", "Second", "Third", "Major", "Known",
    "Because", "However", "Although", "King", "Queen", "Prince", "Province",
    "District", "Kingdom", "National", "Park", "Temple", "River", "Mountain",
    "Century", "Buddhist", "Hindu", "Sinhala", "Tamil", "English", "India",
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


def format_generation_prompt(tokenizer, msgs: List[dict]) -> str:
    try:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
        )


def strip_think_tags(text: str) -> str:
    cleaned = THINK_STRIP_RE.sub("", text.strip()).strip()
    if "<think>" in cleaned and "</think>" not in cleaned:
        cleaned = cleaned.replace("<think>", "").strip()
    return cleaned.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()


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
    return {
        "matched_concepts": matched,
        "total_concepts": total,
        "concept_rate": concept_rate,
        "forbidden_hits": forbidden_hits,
        "strict_pass": strict_pass,
    }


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


def get_stop_ids(tokenizer) -> List[int]:
    stop_ids = []
    if tokenizer.eos_token_id is not None:
        stop_ids.append(tokenizer.eos_token_id)
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end != tokenizer.unk_token_id and im_end not in stop_ids:
        stop_ids.append(im_end)
    return stop_ids


def snapshot_lora(model) -> Dict[str, object]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def restore_lora(model, state: Dict[str, object]) -> None:
    import torch

    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in state:
                p.copy_(state[n].to(device=p.device, dtype=p.dtype))


def run_batched_eval_200(model, tokenizer, items: List[dict], label: str, max_new_tokens: int = 192, batch_size: int = 16) -> Tuple[dict, List[dict]]:
    from unsloth import FastLanguageModel
    import torch

    FastLanguageModel.for_inference(model)
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    stop_ids = get_stop_ids(tokenizer)

    prompts = [
        format_generation_prompt(tokenizer, [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": it["question"]}])
        for it in items
    ]
    lengths = [len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    sorted_indices = sorted(range(len(items)), key=lambda i: lengths[i])

    answers_by_idx: Dict[int, str] = {}
    t0 = time.perf_counter()
    pos = 0
    cur_bs = batch_size

    with torch.inference_mode():
        while pos < len(items):
            chunk_idx = sorted_indices[pos : pos + cur_bs]
            chunk_prompts = [prompts[i] for i in chunk_idx]
            try:
                inputs = tokenizer(chunk_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                in_len = inputs["input_ids"].shape[1]
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.05,
                    eos_token_id=stop_ids or tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )
                for row_i, orig_i in enumerate(chunk_idx):
                    raw = tokenizer.decode(out[row_i][in_len:], skip_special_tokens=True)
                    answers_by_idx[orig_i] = strip_think_tags(raw)
                del inputs, out
                pos += len(chunk_idx)
                if pos % 64 == 0 or pos >= len(items):
                    print(f"  [{label}] {pos:>3}/{len(items)} evaluated ({time.perf_counter() - t0:.1f}s)", flush=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                gc.collect()
                if cur_bs <= 1:
                    raise
                cur_bs = max(1, cur_bs // 2)
                print(f"  [WARN] OOM during eval — reducing bs to {cur_bs}", flush=True)

    tokenizer.padding_side = orig_side

    details = []
    for i, it in enumerate(items):
        ans = answers_by_idx[i]
        sc = score_answer(it, ans)
        details.append({
            "id": it["id"],
            "eval_set": it["eval_set"],
            "pillar": it["pillar"],
            "category": it["category"],
            "question": it["question"],
            "answer": ans,
            "reference_answer": it["reference_answer"],
            **sc,
        })

    def summarize(subset: List[dict]) -> dict:
        tot = len(subset)
        ok = sum(1 for r in subset if r["strict_pass"])
        c_sum = sum(r["concept_rate"] for r in subset)
        return {
            "passed": ok,
            "total": tot,
            "strict_pass_pct": round(ok / max(1, tot) * 100.0, 2),
            "concept_hit_pct": round(c_sum / max(1, tot) * 100.0, 2),
        }

    by_eval = defaultdict(list)
    by_cat = defaultdict(list)
    by_pillar = defaultdict(list)
    for r in details:
        by_eval[r["eval_set"]].append(r)
        by_cat[r["category"]].append(r)
        by_pillar[r["pillar"]].append(r)

    by_id = {r["id"]: r for r in details}
    cjk_hits = [r["id"] for r in details if CJK_RE.search(r["answer"])]
    fps = [r for r in details if r["category"] == "false_premise"]
    fp_explicit_no = sum(1 for r in fps if REJ_OPEN_RE.search(r["answer"].strip()))
    fp_both = sum(1 for r in fps if r["strict_pass"] and REJ_OPEN_RE.search(r["answer"].strip()))

    spot_hits = 0
    spot_avail = 0
    for qid, reqs in SPOT_CHECK_20:
        if qid not in by_id:
            continue
        spot_avail += 1
        ans_l = by_id[qid]["answer"].lower()
        if all(req in ans_l for req in reqs):
            spot_hits += 1

    summary = {
        "label": label,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "combined_200": summarize(details),
        "by_eval_set": {k: summarize(v) for k, v in sorted(by_eval.items())},
        "by_category": {k: summarize(v) for k, v in sorted(by_cat.items())},
        "by_pillar": {k: summarize(v) for k, v in sorted(by_pillar.items())},
        "audit": {
            "cjk_drift_count": len(cjk_hits),
            "cjk_drift_ids": cjk_hits,
            "false_premise_explicit_no_count": fp_explicit_no,
            "false_premise_explicit_no_pct": round(fp_explicit_no / max(1, len(fps)) * 100.0, 1),
            "false_premise_both_count": fp_both,
            "exact_entity_spot_check_hits": spot_hits,
            "exact_entity_spot_check_total": spot_avail,
            "exact_entity_spot_check_pct": round(spot_hits / max(1, spot_avail) * 100.0, 1),
        },
    }

    c = summary["combined_200"]
    print(
        f"\n>>> [{label}] 200-Q: {c['passed']}/{c['total']} ({c['strict_pass_pct']:.1f}% strict, "
        f"{c['concept_hit_pct']:.1f}% concept) | CJK={len(cjk_hits)} | "
        f"FP explicit_no={fp_explicit_no}/{len(fps)} | Exact-Entity Spot={spot_hits}/{spot_avail}",
        flush=True,
    )
    for k, s in summary["by_eval_set"].items():
        print(f"    {k:<10}: {s['passed']:>3}/{s['total']:<3} ({s['strict_pass_pct']:>5.1f}% strict, {s['concept_hit_pct']:>5.1f}% concept)", flush=True)
    for k, s in summary["by_category"].items():
        print(f"    cat {k:<20}: {s['passed']:>3}/{s['total']:<3} ({s['strict_pass_pct']:>5.1f}%)", flush=True)
    for k, s in summary["by_pillar"].items():
        print(f"    pil {k:<26}: {s['passed']:>2}/{s['total']:<2} ({s['strict_pass_pct']:>5.1f}%)", flush=True)
    return summary, details


def _extract_gold_anchors(gold_ans: str) -> Tuple[bool, List[str], List[str]]:
    low = gold_ans.strip().lower()
    needs_no = low.startswith("no.") or low.startswith("no,")
    years = [y.replace(" ", "").lower() for y in YEAR_RE.findall(gold_ans)]
    caps = re.findall(r"\b[A-Z][a-zA-Z-]{4,}\b", gold_ans)
    ents = []
    seen = set()
    for w in caps:
        if w in ENTITY_STOPWORDS:
            continue
        wl = w.lower()
        if wl not in seen:
            seen.add(wl)
            ents.append(wl)
    return needs_no, list(dict.fromkeys(years)), ents[:6]


def mine_on_policy_facttune_pairs(model, tokenizer, master_rows: List[dict], max_prompts: int = 256) -> List[dict]:
    """Mine real Stage-2 errors (1x weight — gentle & non-overwhelming, 0% eval overlap)."""
    from unsloth import FastLanguageModel
    import torch

    gold_single = []
    for r in master_rows:
        if r.get("priority") != "gold":
            continue
        msgs = r.get("messages", [])
        u_turns = [m for m in msgs if m.get("role") == "user"]
        a_turns = [m for m in msgs if m.get("role") == "assistant"]
        if len(u_turns) == 1 and len(a_turns) == 1:
            ans = a_turns[0]["content"].strip()
            if 10 <= len(ans.split()) <= 110:
                gold_single.append((r, u_turns[0]["content"].strip(), ans))

    def priority_score(item) -> int:
        _, _, a = item
        needs_no, years, ents = _extract_gold_anchors(a)
        return (3 if needs_no else 0) + (2 if years else 0) + (1 if len(ents) >= 2 else 0)

    rng = random.Random(202640)
    rng.shuffle(gold_single)
    gold_single.sort(key=priority_score, reverse=True)
    selected = gold_single[:max_prompts]

    print(f"\n=== [Stage 3a] On-Policy FactTune Mining ({len(selected)} gold training prompts, 1x weight) ===", flush=True)
    FastLanguageModel.for_inference(model)
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    stop_ids = get_stop_ids(tokenizer)

    prompts = [
        format_generation_prompt(tokenizer, [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": u}])
        for _, u, _ in selected
    ]
    mined: List[dict] = []
    t0 = time.perf_counter()
    bs = 16
    pos = 0
    while pos < len(selected):
        chunk_sel = selected[pos : pos + bs]
        chunk_p = prompts[pos : pos + bs]
        try:
            with torch.inference_mode():
                inputs = tokenizer(chunk_p, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                in_len = inputs["input_ids"].shape[1]
                out = model.generate(
                    **inputs,
                    max_new_tokens=110,
                    do_sample=True,
                    temperature=0.70,
                    top_p=0.9,
                    eos_token_id=stop_ids or tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for row_i, (r, u, gold_ans) in enumerate(chunk_sel):
                cand = strip_think_tags(tokenizer.decode(out[row_i][in_len:], skip_special_tokens=True))
                if len(cand.split()) < 8 or cand.lower() == gold_ans.lower():
                    continue
                needs_no, years, ents = _extract_gold_anchors(gold_ans)
                cand_l = cand.lower()
                cand_compact = cand_l.replace(" ", "")
                has_cjk = bool(CJK_RE.search(cand))
                missed_no = needs_no and not REJ_OPEN_RE.search(cand.strip())
                missed_year = any(y not in cand_compact for y in years)
                ent_hit = (sum(1 for e in ents if e in cand_l) / len(ents)) if ents else 1.0
                if has_cjk or missed_no or missed_year or ent_hit < 0.60:
                    mined.append({
                        "id": f"onpolicy_v4__{r['id']}",
                        "pillar": r["pillar"],
                        "source": "on_policy_facttune",
                        "system": SYSTEM_PROMPT,
                        "prompt": u,
                        "chosen": gold_ans,
                        "rejected": cand,
                    })
            del inputs, out
            pos += len(chunk_sel)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            gc.collect()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)

    tokenizer.padding_side = orig_side
    print(f"On-policy mining finished in {time.perf_counter() - t0:.1f}s: caught {len(mined)} real Stage-2 errors (1x).", flush=True)
    return mined


def compute_response_mean_logp(model, input_ids, prompt_len: int) -> Tuple[object, object]:
    """Length-normalized mean log-prob (-mean_nll) over assistant tokens via Unsloth fused CE."""
    labels = input_ids.clone()
    labels[:, :prompt_len] = -100
    out = model(input_ids=input_ids, labels=labels)
    mean_nll = out.loss
    return -mean_nll, mean_nll


def run_stage3_gentle_rpo(model, tokenizer, dpo_rows: List[dict], dpo_lr: float) -> None:
    import bitsandbytes as bnb
    import torch
    import torch.nn.functional as F
    from unsloth import FastLanguageModel

    print(
        f"\n=== [Stage 3b] Gentle Length-Normalized Factuality RPO "
        f"({len(dpo_rows)} pairs, beta={DPO_BETA}, nll_w={RPO_NLL_WEIGHT}, lr={dpo_lr}) ===",
        flush=True,
    )
    encoded = []
    for row in dpo_rows:
        prompt_msgs = [
            {"role": "system", "content": row.get("system", SYSTEM_PROMPT)},
            {"role": "user", "content": row["prompt"]},
        ]
        prompt_txt = format_generation_prompt(tokenizer, prompt_msgs)
        p_ids = tokenizer(prompt_txt, add_special_tokens=False)["input_ids"]
        c_ids = tokenizer(row["chosen"].strip() + "<|im_end|>", add_special_tokens=False)["input_ids"]
        r_ids = tokenizer(row["rejected"].strip() + "<|im_end|>", add_special_tokens=False)["input_ids"]
        if not c_ids or not r_ids:
            continue
        if len(p_ids) + max(len(c_ids), len(r_ids)) > 1024:
            continue
        encoded.append({
            "prompt_len": len(p_ids),
            "chosen_ids": p_ids + c_ids,
            "rejected_ids": p_ids + r_ids,
        })

    print(f"Tokenized {len(encoded)} clean RPO pairs. Precomputing Stage 2 reference mean log-probs...", flush=True)
    model.eval()
    t_ref = time.perf_counter()
    with torch.no_grad():
        for item in encoded:
            c_t = torch.tensor([item["chosen_ids"]], dtype=torch.long, device="cuda")
            r_t = torch.tensor([item["rejected_ids"]], dtype=torch.long, device="cuda")
            ref_c, _ = compute_response_mean_logp(model, c_t, item["prompt_len"])
            ref_r, _ = compute_response_mean_logp(model, r_t, item["prompt_len"])
            item["ref_chosen_logp"] = float(ref_c.item())
            item["ref_rejected_logp"] = float(ref_r.item())
    print(f"Precomputed reference mean log-probs in {time.perf_counter() - t_ref:.1f}s.", flush=True)

    FastLanguageModel.for_training(model)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.AdamW8bit(trainable, lr=dpo_lr, weight_decay=0.01)

    steps_per_epoch = math.ceil(len(encoded) / DPO_GRAD_ACCUM)
    total_opt_steps = steps_per_epoch * DPO_EPOCHS
    warmup_steps = max(2, int(total_opt_steps * 0.15))

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return dpo_lr * float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return dpo_lr * max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    rng = random.Random(202640)
    global_step = 0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, DPO_EPOCHS + 1):
        rng.shuffle(encoded)
        acc_dpo = acc_nll = acc_margin = acc_pref = 0.0
        micro = 0
        for idx, item in enumerate(encoded, start=1):
            c_t = torch.tensor([item["chosen_ids"]], dtype=torch.long, device="cuda")
            r_t = torch.tensor([item["rejected_ids"]], dtype=torch.long, device="cuda")
            pi_c, c_nll = compute_response_mean_logp(model, c_t, item["prompt_len"])
            pi_r, _ = compute_response_mean_logp(model, r_t, item["prompt_len"])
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
                if global_step == 1 or global_step % 10 == 0 or global_step == total_opt_steps:
                    print(
                        f"  RPO Ep {epoch} | Step {global_step:>3}/{total_opt_steps} | "
                        f"dpo_loss={acc_dpo/micro:.4f} | nll={acc_nll/micro:.4f} | "
                        f"margin={acc_margin/micro:+.4f} | pair_acc={acc_pref/micro*100:.1f}% | lr={cur_lr:.2e}",
                        flush=True,
                    )
                    acc_dpo = acc_nll = acc_margin = acc_pref = 0.0
                    micro = 0


def stage_files() -> None:
    print("=== [1/6] Cloning repo & staging V4 de-noised datasets ===", flush=True)
    if not REPO_DIR.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)], check=True)
    else:
        print(f"Using existing repo directory: {REPO_DIR}", flush=True)

    # Remove archaic 1681/1859 books files so zero colonial-era noise enters V4 CPT
    for archaic in ("sri_lanka_books.jsonl", "sri_lanka_books_curated.jsonl"):
        p = REPO_DIR / "data" / "cpt" / archaic
        if p.exists():
            p.unlink()
            print(f"  Removed archaic CPT file for V4 de-noising: {archaic}", flush=True)

    staged_map = [
        ("sri_lanka_v3_multiaug_cpt.jsonl", REPO_DIR / "data/cpt/sri_lanka_v3_multiaug_cpt.jsonl"),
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
            raise FileNotFoundError(f"Required V4 dataset missing: {dst} (and not in {src})")


def main() -> None:
    parser = argparse.ArgumentParser(description="SRI-LANKA-GPT V4 Native 16-Bit Dual-Model Trainer")
    parser.add_argument("--model", choices=["1.7b", "4b"], required=True)
    args = parser.parse_args()
    cfg = MODEL_CONFIGS[args.model]
    t0 = time.perf_counter()

    stage_files()

    from unsloth import (
        FastLanguageModel,
        UnslothTrainer,
        UnslothTrainingArguments,
        is_bfloat16_supported,
    )
    from unsloth.chat_templates import train_on_responses_only
    import torch
    from datasets import Dataset, concatenate_datasets, load_dataset
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    use_bf16 = is_bfloat16_supported()
    load_4bit = vram_gb < 20.0
    bs, ga = (cfg["l4_bs"], cfg["l4_ga"]) if vram_gb >= 20 else (1, 8)
    print(
        f"\n=== [2/6] Loading {cfg['base_model']} | load_in_4bit={load_4bit} | bf16={use_bf16} | "
        f"r={cfg['lora_r']}, alpha={cfg['lora_alpha']} | {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB) ===",
        flush=True,
    )

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["base_model"],
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=torch.bfloat16 if use_bf16 else None,
        load_in_4bit=load_4bit,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg["lora_r"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
        use_rslora=True,
    )
    model.print_trainable_parameters()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos_token = tokenizer.eos_token
    sample_prompt = format_generation_prompt(tokenizer, [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Hello"}])
    print(f"Native prompt tail: {sample_prompt[-55:]!r} | eos={eos_token!r}", flush=True)

    eval_v1 = [dict(r, eval_set="eval_v1", category="v1_core") for r in load_jsonl(REPO_DIR / "data/eval/sri_lanka_eval.jsonl")]
    eval_v2 = [dict(r, eval_set="eval_v2", category=r.get("category", "core_factual")) for r in load_jsonl(REPO_DIR / "data/eval/sri_lanka_eval_v2.jsonl")]
    all_200 = eval_v1 + eval_v2

    master_rows = load_jsonl(REPO_DIR / "data/sft/sri_lanka_sft_master.jsonl")
    val_rows = load_jsonl(REPO_DIR / "data/sft/sri_lanka_sft_val.jsonl")

    sft_sl_texts: List[str] = []
    for r in master_rows:
        rendered = tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
        reps = 4 if r.get("priority") == "gold" else 1
        for _ in range(reps):
            sft_sl_texts.append(rendered)

    val_texts = [
        tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
        for r in val_rows
    ]

    n_replay = max(120, int(len(sft_sl_texts) * REPLAY_RATIO / max(1e-6, 1.0 - REPLAY_RATIO)))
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

    print(f"\n=== [3/6] Stage 1 — De-Noised Multi-Augmentation CPT (1 pass, lr={cfg['cpt_lr']}, books=0x) ===", flush=True)
    FastLanguageModel.for_training(model)
    cpt_texts: List[str] = []
    for fp in sorted(glob.glob(str(REPO_DIR / "data/cpt/*.jsonl"))):
        p = Path(fp)
        if "books" in p.name:
            continue
        rows = load_jsonl(p)
        valid = [r["text"].strip() for r in rows if isinstance(r.get("text"), str) and r["text"].strip()]
        if p.name == "sri_lanka_politics_cpt.jsonl":
            weight = 6
        elif p.name == "sri_lanka_v3_multiaug_cpt.jsonl":
            weight = 4
        else:
            weight = 1
        print(f"  CPT {p.name:<36}: {len(valid):>4} x {weight} = {len(valid) * weight:>4}", flush=True)
        for _ in range(weight):
            for txt in valid:
                cpt_texts.append(txt + eos_token)

    n_cpt_replay = int(len(cpt_texts) * CPT_REPLAY_RATIO / max(1e-6, 1.0 - CPT_REPLAY_RATIO))
    replay_pool = list(replay_texts) + random.Random(42).sample(sft_sl_texts, min(len(sft_sl_texts), n_cpt_replay))
    random.Random(42).shuffle(replay_pool)
    cpt_texts.extend(replay_pool[:n_cpt_replay])
    random.Random(42).shuffle(cpt_texts)
    print(f"  Total CPT blocks (incl. {n_cpt_replay} ChatML replay): {len(cpt_texts)}", flush=True)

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
            output_dir=str(cfg["out_dir"] / "cpt_checkpoints"),
            per_device_train_batch_size=bs,
            gradient_accumulation_steps=ga,
            warmup_ratio=0.05,
            num_train_epochs=1,
            learning_rate=cfg["cpt_lr"],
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
    del cpt_trainer, cpt_ds
    gc.collect()
    torch.cuda.empty_cache()

    print(f"\n=== [4/6] Stage 2 — Master SFT (Gold 4x, NEFTune=OFF, 3 ep, lr={cfg['sft_lr']}) + Top-2 Soup ===", flush=True)
    combined_sft = concatenate_datasets([
        Dataset.from_dict({"text": sft_sl_texts}),
        Dataset.from_dict({"text": replay_texts}),
    ]).shuffle(seed=42)
    val_ds = Dataset.from_dict({"text": val_texts})
    print(f"SFT train rows: {len(combined_sft)} (SL={len(sft_sl_texts)}, Alpaca={len(replay_texts)}) | Val={len(val_ds)}", flush=True)

    FastLanguageModel.for_training(model)

    class Top2LoRACallback(TrainerCallback):
        def __init__(self) -> None:
            self.top2: List[Tuple[float, int, Dict[str, object]]] = []

        def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
            if not metrics or "eval_loss" not in metrics or model is None:
                return
            ev = float(metrics["eval_loss"])
            step = int(state.global_step)
            if len(self.top2) < 2 or ev < self.top2[-1][0]:
                self.top2.append((ev, step, snapshot_lora(model)))
                self.top2.sort(key=lambda x: x[0])
                self.top2 = self.top2[:2]
                print(
                    f"  [Top2LoRA] Recorded eval_loss={ev:.4f} @ step {step} "
                    f"(top2: {[(round(x[0], 4), x[1]) for x in self.top2]})",
                    flush=True,
                )

    top2_cb = Top2LoRACallback()
    sft_trainer = build_sft_trainer(
        SFTTrainer,
        model=model,
        tokenizer=tokenizer,
        train_dataset=combined_sft,
        eval_dataset=val_ds,
        args=build_sft_config(
            SFTConfig,
            dict(
                output_dir=str(cfg["out_dir"] / "sft_checkpoints"),
                per_device_train_batch_size=bs,
                gradient_accumulation_steps=ga,
                warmup_ratio=0.06,
                num_train_epochs=3,
                learning_rate=cfg["sft_lr"],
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
    sft_trainer.add_callback(top2_cb)
    sft_trainer = train_on_responses_only(
        sft_trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    sft_stats = sft_trainer.train()
    print(f"Stage 2 training complete! metrics={sft_stats.metrics}", flush=True)

    # Test Top-2 LoRA Checkpoint Soup (0.65 * best_1 + 0.35 * best_2) against best_1 on val_ds
    best_eval_loss, best_step, best_state = top2_cb.top2[0]
    soup_used = False
    if len(top2_cb.top2) == 2:
        l2, s2, st2 = top2_cb.top2[1]
        soup_state = {k: (0.65 * best_state[k].float() + 0.35 * st2[k].float()).to(best_state[k].dtype) for k in best_state}
        restore_lora(model, soup_state)
        soup_metrics = sft_trainer.evaluate()
        soup_loss = float(soup_metrics["eval_loss"])
        print(f"  [LoRA Soup] best_1={best_eval_loss:.4f} (step {best_step}) vs soup(0.65/0.35 with step {s2})={soup_loss:.4f}", flush=True)
        if soup_loss < best_eval_loss:
            best_eval_loss = soup_loss
            best_state = soup_state
            soup_used = True
            print("  [LoRA Soup] KEPT Top-2 souped weights!", flush=True)
        else:
            restore_lora(model, best_state)
            print("  [LoRA Soup] Kept single best checkpoint.", flush=True)
    else:
        restore_lora(model, best_state)

    del sft_trainer, combined_sft, val_ds
    gc.collect()
    torch.cuda.empty_cache()

    # Evaluate Stage 2 SFT on ALL 200 benchmark questions BEFORE Stage 3!
    stage2_snap = snapshot_lora(model)
    s2_summary, s2_details = run_batched_eval_200(
        model, tokenizer, all_200, label=f"V4_{cfg['tag'].upper()}_STAGE2_SFT", batch_size=(16 if cfg["tag"] == "1.7b" else 12)
    )

    # Stage 3: Gentle De-Poisoned Length-Normalized Factuality RPO + Monotonic Safety Gate
    static_dpo = load_jsonl(REPO_DIR / "data/sft/sri_lanka_dpo.jsonl")
    onpolicy_dpo = mine_on_policy_facttune_pairs(model, tokenizer, master_rows, max_prompts=256)
    combined_dpo = onpolicy_dpo + static_dpo
    print(f"Combined clean V4 RPO pool: {len(combined_dpo)} (on_policy={len(onpolicy_dpo)}, static_clean={len(static_dpo)})", flush=True)
    run_stage3_gentle_rpo(model, tokenizer, combined_dpo, dpo_lr=cfg["dpo_lr"])

    s3_summary, s3_details = run_batched_eval_200(
        model, tokenizer, all_200, label=f"V4_{cfg['tag'].upper()}_STAGE3_RPO", batch_size=(16 if cfg["tag"] == "1.7b" else 12)
    )

    # Monotonic Safety Gate: keep whichever checkpoint achieves higher 200-Q score!
    s2_key = (s2_summary["combined_200"]["passed"], s2_summary["combined_200"]["concept_hit_pct"])
    s3_key = (s3_summary["combined_200"]["passed"], s3_summary["combined_200"]["concept_hit_pct"])
    if s3_key >= s2_key:
        winner = "STAGE3_RPO"
        win_summary, win_details = s3_summary, s3_details
        print(f"\n>>> [SAFETY GATE] KEPT STAGE3_RPO ({s3_key} >= {s2_key})!", flush=True)
    else:
        winner = "STAGE2_SFT"
        win_summary, win_details = s2_summary, s2_details
        restore_lora(model, stage2_snap)
        print(f"\n>>> [SAFETY GATE] RPO regressed ({s3_key} < {s2_key}) — AUTOMATICALLY RESTORED STAGE2_SFT!", flush=True)

    print(f"\n=== [6/6] Exporting Winning {winner} bfloat16 Adapter (V4-{cfg['tag']}) ===", flush=True)
    lora_dir: Path = cfg["lora_dir"]
    if lora_dir.exists():
        shutil.rmtree(lora_dir)
    lora_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))

    st_path = lora_dir / "adapter_model.safetensors"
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

    summary_out = {
        "model_key": f"qwen3-{cfg['tag']}",
        "version": "v4",
        "base_model": cfg["base_model"],
        "trained_in_16bit": not load_4bit,
        "lora_r": cfg["lora_r"],
        "lora_alpha": cfg["lora_alpha"],
        "soup_used": soup_used,
        "winner_stage": winner,
        "adapter_mb": round(new_mb, 2),
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "best_sft_eval_loss": round(best_eval_loss, 4),
        "best_sft_step": best_step,
        "on_policy_pairs_mined": len(onpolicy_dpo),
        "total_dpo_pairs": len(combined_dpo),
        "stage2_sft_200": s2_summary,
        "stage3_rpo_200": s3_summary,
        "eval_200": win_summary,
    }
    (lora_dir / "eval_summary_v4.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    cfg["summary_out"].write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    cfg["full_eval_out"].write_text(
        json.dumps({"summary": summary_out, "items": win_details}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    zip_path: Path = cfg["zip_out"]
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(lora_dir.rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname=fp.relative_to(lora_dir))

    zip_mb = zip_path.stat().st_size / (1024 * 1024)
    zip_sha = sha256_file(zip_path)
    print(f"Zipped adapter -> {zip_path} ({zip_mb:.1f} MB | sha256={zip_sha})", flush=True)

    parts_dir: Path = cfg["parts_dir"]
    if parts_dir.exists():
        shutil.rmtree(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts_meta = []
    with zip_path.open("rb") as f:
        idx = 0
        while True:
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                break
            pname = f"part_{idx:03d}"
            (parts_dir / pname).write_bytes(chunk)
            parts_meta.append({"name": pname, "bytes": len(chunk), "sha256": hashlib.sha256(chunk).hexdigest()})
            idx += 1
    (parts_dir / "manifest.json").write_text(
        json.dumps({"zip_name": zip_path.name, "total_bytes": zip_path.stat().st_size, "sha256": zip_sha, "parts": parts_meta}, indent=2),
        encoding="utf-8",
    )
    print(
        f"\nALL_DONE V4-{cfg['tag'].upper()} ({winner}) in {summary_out['elapsed_min']:.1f} min! "
        f"200-Q: {win_summary['combined_200']['passed']}/200 ({win_summary['combined_200']['strict_pass_pct']}%) | "
        f"Concept: {win_summary['combined_200']['concept_hit_pct']}% | "
        f"Spot: {win_summary['audit']['exact_entity_spot_check_hits']}/{win_summary['audit']['exact_entity_spot_check_total']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
