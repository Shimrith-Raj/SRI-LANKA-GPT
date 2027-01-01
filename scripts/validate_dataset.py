#!/usr/bin/env python3
"""
Validate all SRI-LANKA-GPT V2 datasets before training or publishing.

Checks:
  - All CPT files matching data/cpt/*.jsonl
  - SFT files: sri_lanka_seed_sft.jsonl, sri_lanka_feedback_sft.jsonl,
               sri_lanka_sft_master.jsonl, sri_lanka_sft_val.jsonl
  - DPO file:  sri_lanka_dpo.jsonl
  - Eval files: sri_lanka_eval.jsonl (v1, 50 items) & sri_lanka_eval_v2.jsonl (v2, 150 items)

Verifies valid JSONL, required keys, non-empty content, minimum word counts,
duplicate ID/prompt detection, master/val disjointness, Eval v1/v2 disjointness,
ZERO exact train/eval prompt leakage across ALL SFT & DPO datasets,
ZERO high-Jaccard (>=0.65) leakage on Master SFT / Val SFT / DPO against Eval v1+v2,
10/10 pillar coverage, and GitHub-safe file sizes (<48 MB).
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent

EXPECTED_PILLARS: List[str] = [
    "ancient_medieval_history",
    "colonial_modern_history",
    "geography_climate",
    "cuisine_food",
    "culture_arts_festivals",
    "religions_philosophy",
    "unesco_landmarks",
    "wildlife_biodiversity",
    "people_languages_society",
    "economy_governance_symbols",
]

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do", "does",
    "for", "from", "give", "how", "i", "in", "is", "it", "its", "lanka", "lankan",
    "lankans", "lankas", "me", "name", "of", "on", "or", "sri", "tell", "that",
    "the", "their", "them", "there", "these", "this", "to", "was", "were", "what",
    "whats", "when", "where", "which", "who", "why", "with", "you", "your",
    "about", "explain", "describe", "overview", "concise", "briefly", "main",
}

CPT_DIR = ROOT / "data" / "cpt"
SEED_SFT_PATH = ROOT / "data" / "sft" / "sri_lanka_seed_sft.jsonl"
FEEDBACK_SFT_PATH = ROOT / "data" / "sft" / "sri_lanka_feedback_sft.jsonl"
MASTER_SFT_PATH = ROOT / "data" / "sft" / "sri_lanka_sft_master.jsonl"
VAL_SFT_PATH = ROOT / "data" / "sft" / "sri_lanka_sft_val.jsonl"
DEV_QA_PATH = ROOT / "data" / "sft" / "sri_lanka_dev_qa.jsonl"
DPO_PATH = ROOT / "data" / "sft" / "sri_lanka_dpo.jsonl"
EVAL_V1_PATH = ROOT / "data" / "eval" / "sri_lanka_eval.jsonl"
EVAL_V2_PATH = ROOT / "data" / "eval" / "sri_lanka_eval_v2.jsonl"
MAX_FILE_MB = 48.0


def normalize_prompt(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text)


def content_tokens(text: str) -> Set[str]:
    return {t for t in normalize_prompt(text).split() if len(t) >= 2 and t not in STOPWORDS}


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_jsonl(path: Path) -> Tuple[List[dict], List[str]]:
    errors: List[str] = []
    rows: List[dict] = []
    if not path.exists():
        return [], [f"Missing file: {path}"]
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"{path.name}:{line_no}: Invalid JSON: {exc}")
                continue
            if not isinstance(obj, dict):
                errors.append(f"{path.name}:{line_no}: Expected JSON object")
                continue
            rows.append(obj)
    return rows, errors


def est_tokens(words: int) -> int:
    return int(round(words * 1.33))


def validate_cpt_file(
    path: Path, rows: List[dict], seen_ids: Set[str]
) -> Tuple[List[str], Counter, int]:
    errors: List[str] = []
    required = {"id", "pillar", "title", "section", "text", "word_count", "url", "license"}
    pillar_counts: Counter = Counter()
    total_words = 0

    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_FILE_MB:
        errors.append(f"FILE SIZE LIMIT: {path.name} is {size_mb:.2f} MB (> {MAX_FILE_MB:.0f} MB)")

    for idx, row in enumerate(rows, start=1):
        missing = required - set(row.keys())
        if missing:
            errors.append(f"{path.name} row {idx}: missing keys {sorted(missing)}")
            continue
        rid = row["id"]
        if rid in seen_ids:
            errors.append(f"{path.name} row {idx}: duplicate id '{rid}'")
        seen_ids.add(rid)

        text = str(row["text"]).strip()
        wc = len(text.split())
        if wc < 30:
            errors.append(f"{path.name} row {idx} ({rid}): text too short ({wc} words)")
        pillar = row["pillar"]
        if pillar not in EXPECTED_PILLARS:
            errors.append(f"{path.name} row {idx} ({rid}): unknown pillar '{pillar}'")
        pillar_counts[pillar] += 1
        total_words += wc

    return errors, pillar_counts, total_words


def validate_sft_file(
    path: Path, rows: List[dict], require_all_pillars: bool = True
) -> Tuple[List[str], Counter, int, Dict[str, str]]:
    errors: List[str] = []
    required = {"id", "pillar", "messages"}
    pillar_counts: Counter = Counter()
    total_words = 0
    seen_ids: Set[str] = set()
    prompts: Dict[str, str] = {}

    size_mb = path.stat().st_size / (1024 * 1024) if path.exists() else 0.0
    if size_mb > MAX_FILE_MB:
        errors.append(f"FILE SIZE LIMIT: {path.name} is {size_mb:.2f} MB")

    for idx, row in enumerate(rows, start=1):
        missing = required - set(row.keys())
        if missing:
            errors.append(f"{path.name} row {idx}: missing keys {sorted(missing)}")
            continue
        rid = row["id"]
        if rid in seen_ids:
            errors.append(f"{path.name} row {idx}: duplicate id '{rid}'")
        seen_ids.add(rid)

        pillar = row["pillar"]
        if pillar not in EXPECTED_PILLARS:
            errors.append(f"{path.name} row {idx} ({rid}): unknown pillar '{pillar}'")
        pillar_counts[pillar] += 1

        messages = row["messages"]
        if not isinstance(messages, list) or len(messages) < 2:
            errors.append(f"{path.name} row {idx} ({rid}): messages must be list of >=2 turns")
            continue

        roles = [m.get("role") for m in messages if isinstance(m, dict)]
        if "user" not in roles or "assistant" not in roles:
            errors.append(f"{path.name} row {idx} ({rid}): must contain user & assistant")
            continue

        for m_idx, msg in enumerate(messages):
            role = msg.get("role")
            content = str(msg.get("content", "")).strip()
            if role not in ("system", "user", "assistant"):
                errors.append(f"{path.name} row {idx} ({rid}) msg {m_idx}: invalid role '{role}'")
            if not content:
                errors.append(f"{path.name} row {idx} ({rid}) msg {m_idx}: empty content")
            wc = len(content.split())
            total_words += wc
            if role == "assistant" and wc < 10:
                errors.append(
                    f"{path.name} row {idx} ({rid}) msg {m_idx}: assistant answer too short ({wc} words)"
                )

        first_user = next(
            (str(m.get("content", "")) for m in messages if m.get("role") == "user"), ""
        )
        np = normalize_prompt(first_user)
        if np in prompts:
            errors.append(f"{path.name} row {idx} ({rid}): duplicate first user prompt '{first_user}'")
        prompts[np] = first_user

    if require_all_pillars:
        for p in EXPECTED_PILLARS:
            if pillar_counts[p] == 0:
                errors.append(f"{path.name} missing coverage for pillar '{p}'")

    return errors, pillar_counts, total_words, prompts


def validate_dpo_file(path: Path, rows: List[dict]) -> Tuple[List[str], Counter, Dict[str, str]]:
    errors: List[str] = []
    required = {"id", "pillar", "system", "prompt", "chosen", "rejected"}
    pillar_counts: Counter = Counter()
    seen_ids: Set[str] = set()
    prompts: Dict[str, str] = {}

    for idx, row in enumerate(rows, start=1):
        missing = required - set(row.keys())
        if missing:
            errors.append(f"{path.name} row {idx}: missing keys {sorted(missing)}")
            continue
        rid = row["id"]
        if rid in seen_ids:
            errors.append(f"{path.name} row {idx}: duplicate id '{rid}'")
        seen_ids.add(rid)

        pillar = row["pillar"]
        if pillar not in EXPECTED_PILLARS:
            errors.append(f"{path.name} row {idx} ({rid}): unknown pillar '{pillar}'")
        pillar_counts[pillar] += 1

        prompt = str(row["prompt"]).strip()
        chosen = str(row["chosen"]).strip()
        rejected = str(row["rejected"]).strip()
        if chosen == rejected:
            errors.append(f"{path.name} row {idx} ({rid}): chosen == rejected")
        if len(chosen.split()) < 10 or len(rejected.split()) < 10:
            errors.append(f"{path.name} row {idx} ({rid}): chosen/rejected too short")
        np = normalize_prompt(prompt)
        if np in prompts:
            errors.append(f"{path.name} row {idx} ({rid}): duplicate prompt '{prompt}'")
        prompts[np] = prompt

    for p in EXPECTED_PILLARS:
        if pillar_counts[p] == 0:
            errors.append(f"{path.name} missing coverage for pillar '{p}'")

    return errors, pillar_counts, prompts


def validate_eval_file(
    path: Path, rows: List[dict], is_v2: bool = False
) -> Tuple[List[str], Counter, int, Dict[str, str]]:
    errors: List[str] = []
    required = {"id", "pillar", "question", "expected_keywords", "reference_answer"}
    if is_v2:
        required |= {"category", "required_concepts", "forbidden_concepts", "check_negation"}
    pillar_counts: Counter = Counter()
    total_words = 0
    seen_ids: Set[str] = set()
    norm_to_raw: Dict[str, str] = {}

    for idx, row in enumerate(rows, start=1):
        missing = required - set(row.keys())
        if missing:
            errors.append(f"{path.name} row {idx}: missing keys {sorted(missing)}")
            continue
        rid = row["id"]
        if rid in seen_ids:
            errors.append(f"{path.name} row {idx}: duplicate id '{rid}'")
        seen_ids.add(rid)

        pillar = row["pillar"]
        if pillar not in EXPECTED_PILLARS:
            errors.append(f"{path.name} row {idx} ({rid}): unknown pillar '{pillar}'")
        pillar_counts[pillar] += 1

        q = str(row["question"]).strip()
        ref = str(row["reference_answer"]).strip()
        kws = row["expected_keywords"]
        if len(q.split()) < 3:
            errors.append(f"{path.name} row {idx} ({rid}): question too short")
        if len(ref.split()) < 6:
            errors.append(f"{path.name} row {idx} ({rid}): reference_answer too short")
        if not isinstance(kws, list) or len(kws) < 2 or not all(str(k).strip() for k in kws):
            errors.append(f"{path.name} row {idx} ({rid}): expected_keywords must have >=2 items")

        np = normalize_prompt(q)
        if np in norm_to_raw:
            errors.append(f"{path.name} row {idx} ({rid}): duplicate question '{q}'")
        norm_to_raw[np] = q
        total_words += len(q.split()) + len(ref.split())

    for p in EXPECTED_PILLARS:
        if pillar_counts[p] == 0:
            errors.append(f"{path.name} missing coverage for pillar '{p}'")

    return errors, pillar_counts, total_words, norm_to_raw


def main() -> int:
    all_errors: List[str] = []

    cpt_files = sorted(CPT_DIR.glob("*.jsonl")) if CPT_DIR.exists() else []
    if not cpt_files:
        all_errors.append(f"No CPT JSONL files found in {CPT_DIR}")

    total_cpt_rows = 0
    total_cpt_words = 0
    total_cpt_mb = 0.0
    cpt_counts: Counter = Counter()
    seen_cpt_ids: Set[str] = set()
    cpt_summaries: List[str] = []

    for cpt_path in cpt_files:
        rows, err = load_jsonl(cpt_path)
        all_errors.extend(err)
        c_err, c_cnt, c_words = validate_cpt_file(cpt_path, rows, seen_cpt_ids)
        all_errors.extend(c_err)
        mb = cpt_path.stat().st_size / (1024 * 1024)
        total_cpt_rows += len(rows)
        total_cpt_words += c_words
        total_cpt_mb += mb
        cpt_counts.update(c_cnt)
        cpt_summaries.append(
            f"  - {cpt_path.name:<36} {len(rows):>6} passages | {c_words:>9,} words | ~{est_tokens(c_words):>10,} tokens | {mb:>5.2f} MB"
        )

    for p in EXPECTED_PILLARS:
        if cpt_counts[p] == 0:
            all_errors.append(f"CPT (combined) missing coverage for pillar '{p}'")

    seed_rows, e1 = load_jsonl(SEED_SFT_PATH)
    fb_rows, e2 = load_jsonl(FEEDBACK_SFT_PATH)
    master_rows, e3 = load_jsonl(MASTER_SFT_PATH)
    val_rows, e4 = load_jsonl(VAL_SFT_PATH)
    dev_rows, e_dev = load_jsonl(DEV_QA_PATH)
    dpo_rows, e5 = load_jsonl(DPO_PATH)
    eval1_rows, e6 = load_jsonl(EVAL_V1_PATH)
    eval2_rows, e7 = load_jsonl(EVAL_V2_PATH)
    all_errors.extend(e1 + e2 + e3 + e4 + e_dev + e5 + e6 + e7)

    s_err, s_cnt, s_w, seed_p = validate_sft_file(SEED_SFT_PATH, seed_rows, require_all_pillars=True)
    f_err, f_cnt, f_w, fb_p = validate_sft_file(FEEDBACK_SFT_PATH, fb_rows, require_all_pillars=False)
    m_err, m_cnt, m_w, master_p = validate_sft_file(MASTER_SFT_PATH, master_rows, require_all_pillars=True)
    v_err, v_cnt, v_w, val_p = validate_sft_file(VAL_SFT_PATH, val_rows, require_all_pillars=True)
    d_err, d_cnt, dpo_p = validate_dpo_file(DPO_PATH, dpo_rows)
    ev1_err, ev1_cnt, ev1_w, ev1_p = validate_eval_file(EVAL_V1_PATH, eval1_rows, is_v2=False)
    ev2_err, ev2_cnt, ev2_w, ev2_p = validate_eval_file(EVAL_V2_PATH, eval2_rows, is_v2=True)
    all_errors.extend(s_err + f_err + m_err + v_err + d_err + ev1_err + ev2_err)

    # Validate V5 Dev-QA-80 closed-book probe
    dev_cnt: Counter = Counter()
    dev_p: Dict[str, str] = {}
    dev_seen_ids: Set[str] = set()
    for idx, row in enumerate(dev_rows, start=1):
        req = {"id", "pillar", "category", "question", "required_concepts", "forbidden_concepts", "check_negation", "reference_answer"}
        miss = req - set(row.keys())
        if miss:
            all_errors.append(f"{DEV_QA_PATH.name} row {idx}: missing keys {sorted(miss)}")
            continue
        if row["id"] in dev_seen_ids:
            all_errors.append(f"{DEV_QA_PATH.name} row {idx}: duplicate id '{row['id']}'")
        dev_seen_ids.add(row["id"])
        dev_cnt[row["pillar"]] += 1
        np = normalize_prompt(row["question"])
        if np in dev_p:
            all_errors.append(f"{DEV_QA_PATH.name} row {idx}: duplicate question")
        dev_p[np] = row["question"]
    if len(dev_rows) != 80:
        all_errors.append(f"{DEV_QA_PATH.name}: expected 80 items, found {len(dev_rows)}")
    for p in EXPECTED_PILLARS:
        if dev_cnt[p] == 0:
            all_errors.append(f"{DEV_QA_PATH.name} missing coverage for pillar '{p}'")

    # Disjointness checks
    mv_overlap = set(master_p.keys()) & set(val_p.keys())
    if mv_overlap:
        all_errors.append(f"Master/Val SFT overlap detected: {len(mv_overlap)} prompts")

    ev_overlap = set(ev1_p.keys()) & set(ev2_p.keys())
    if ev_overlap:
        all_errors.append(f"Eval v1/v2 overlap detected: {len(ev_overlap)} prompts")

    all_eval_prompts = {**ev1_p, **ev2_p}
    eval_tok_list = [(raw, content_tokens(raw)) for raw in all_eval_prompts.values()]

    # Exact leakage check across ALL training sets vs Eval v1+v2
    exact_leaks = 0
    for label, pdict in [
        ("seed_sft", seed_p),
        ("feedback_sft", fb_p),
        ("sft_master", master_p),
        ("sft_val", val_p),
        ("dpo", dpo_p),
        ("dev_qa_80", dev_p),
    ]:
        hits = set(pdict.keys()) & set(all_eval_prompts.keys())
        for h in sorted(hits):
            exact_leaks += 1
            all_errors.append(f"EXACT LEAKAGE ({label} vs eval): '{all_eval_prompts[h]}'")

    # Exact leakage check across V5 train sets vs dev_qa_80
    for label, pdict in [("sft_master", master_p), ("sft_val", val_p), ("dpo", dpo_p)]:
        hits = set(pdict.keys()) & set(dev_p.keys())
        for h in sorted(hits):
            exact_leaks += 1
            all_errors.append(f"EXACT LEAKAGE ({label} vs dev_qa_80): '{dev_p[h]}'")

    # High-Jaccard leakage check on V5 generated sets (master, val, dpo, dev_qa_80) vs Eval v1+v2
    jaccard_leaks = 0
    for label, pdict in [("sft_master", master_p), ("sft_val", val_p), ("dpo", dpo_p), ("dev_qa_80", dev_p)]:
        for raw_p in pdict.values():
            ptoks = content_tokens(raw_p)
            if len(ptoks) < 3:
                continue
            for ev_raw, etoks in eval_tok_list:
                if len(etoks) >= 3 and jaccard(ptoks, etoks) >= 0.65:
                    jaccard_leaks += 1
                    all_errors.append(
                        f"JACCARD LEAKAGE ({label} vs eval): '{raw_p}' ~ '{ev_raw}'"
                    )

    # High-Jaccard leakage check on train sets vs dev_qa_80
    dev_tok_list = [(raw, content_tokens(raw)) for raw in dev_p.values()]
    for label, pdict in [("sft_master", master_p), ("sft_val", val_p), ("dpo", dpo_p)]:
        for raw_p in pdict.values():
            ptoks = content_tokens(raw_p)
            if len(ptoks) < 3:
                continue
            for dev_raw, dtoks in dev_tok_list:
                if len(dtoks) >= 3 and jaccard(ptoks, dtoks) >= 0.65:
                    jaccard_leaks += 1
                    all_errors.append(
                        f"JACCARD LEAKAGE ({label} vs dev_qa_80): '{raw_p}' ~ '{dev_raw}'"
                    )

    print("=" * 98)
    print("SRI-LANKA-GPT V2 DATASET VALIDATION REPORT")
    print("=" * 98)
    print(f"CPT Files ({len(cpt_files)}):")
    for line in cpt_summaries:
        print(line)
    print(
        f"CPT TOTAL:                             {total_cpt_rows:>6} passages | "
        f"{total_cpt_words:>9,} words | ~{est_tokens(total_cpt_words):>10,} tokens | {total_cpt_mb:>5.2f} MB"
    )
    print("-" * 98)
    print(f"Seed SFT    : {len(seed_rows):>5} rows | {s_w:>8,} words")
    print(f"Feedback SFT: {len(fb_rows):>5} rows | {f_w:>8,} words")
    print(f"Master SFT  : {len(master_rows):>5} rows | {m_w:>8,} words | {MASTER_SFT_PATH.stat().st_size / 1024:>6.1f} KB")
    print(f"Val SFT     : {len(val_rows):>5} rows | {v_w:>8,} words | {VAL_SFT_PATH.stat().st_size / 1024:>6.1f} KB")
    print(f"Dev QA Probe: {len(dev_rows):>5} items | {DEV_QA_PATH.stat().st_size / 1024:>6.1f} KB")
    print(f"DPO Pairs   : {len(dpo_rows):>5} pairs | {DPO_PATH.stat().st_size / 1024:>6.1f} KB")
    print(f"Eval v1     : {len(eval1_rows):>5} items | {ev1_w:>8,} words")
    print(f"Eval v2     : {len(eval2_rows):>5} items | {ev2_w:>8,} words")
    print(f"Exact Train/Eval Leaks: {exact_leaks} | High-Jaccard (>=0.65) Leaks: {jaccard_leaks}")
    print("-" * 98)
    print(f"{'Pillar':<28} {'CPT':>7} {'Master':>8} {'Val':>5} {'DPO':>6} {'Ev1':>5} {'Ev2':>5}")
    print("-" * 98)
    for pillar in EXPECTED_PILLARS:
        print(
            f"{pillar:<28} {cpt_counts[pillar]:>7} {m_cnt[pillar]:>8} {v_cnt[pillar]:>5} "
            f"{d_cnt[pillar]:>6} {ev1_cnt[pillar]:>5} {ev2_cnt[pillar]:>5}"
        )
    print("=" * 98)

    if all_errors:
        print(f"\nFAILED with {len(all_errors)} error(s):")
        for e in all_errors[:40]:
            print(f"  [ERROR] {e}")
        return 1

    print("\nPASSED: All V2 checks succeeded (0 errors, 0 exact/Jaccard leakage, 10/10 pillars covered).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
