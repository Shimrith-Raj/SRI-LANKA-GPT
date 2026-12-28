#!/usr/bin/env python3
"""
Validate all SRI-LANKA-GPT datasets before training or publishing to GitHub.

Checks:
  - All CPT files matching data/cpt/*.jsonl
  - data/sft/sri_lanka_seed_sft.jsonl
  - data/eval/sri_lanka_eval.jsonl

Verifies valid JSONL, required keys, non-empty content, minimum word counts,
duplicate prompt detection, ZERO train/eval prompt leakage (normalized text),
10/10 Sri Lanka knowledge pillar coverage, and GitHub-safe file sizes (<48 MB).
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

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

CPT_DIR = Path("data/cpt")
SFT_PATH = Path("data/sft/sri_lanka_seed_sft.jsonl")
EVAL_PATH = Path("data/eval/sri_lanka_eval.jsonl")
MAX_FILE_MB = 48.0


def normalize_prompt(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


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
                errors.append(f"{path}:{line_no}: Invalid JSON: {exc}")
                continue
            if not isinstance(obj, dict):
                errors.append(f"{path}:{line_no}: Expected JSON object")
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
        errors.append(
            f"FILE SIZE LIMIT: {path} is {size_mb:.2f} MB (exceeds {MAX_FILE_MB:.0f} MB GitHub safety limit)"
        )

    for idx, row in enumerate(rows, start=1):
        missing = required - set(row.keys())
        if missing:
            errors.append(f"{path} row {idx}: missing keys {sorted(missing)}")
            continue
        rid = row["id"]
        if rid in seen_ids:
            errors.append(f"{path} row {idx}: duplicate id '{rid}'")
        seen_ids.add(rid)

        text = str(row["text"]).strip()
        wc = len(text.split())
        if wc < 30:
            errors.append(f"{path} row {idx} ({rid}): text too short ({wc} words)")
        pillar = row["pillar"]
        if pillar not in EXPECTED_PILLARS:
            errors.append(f"{path} row {idx} ({rid}): unknown pillar '{pillar}'")
        pillar_counts[pillar] += 1
        total_words += wc

    return errors, pillar_counts, total_words


def validate_sft(rows: List[dict]) -> Tuple[List[str], Counter, int, Set[str]]:
    errors: List[str] = []
    required = {"id", "pillar", "messages"}
    pillar_counts: Counter = Counter()
    total_words = 0
    seen_ids: Set[str] = set()
    seen_prompts: Set[str] = set()

    size_mb = SFT_PATH.stat().st_size / (1024 * 1024) if SFT_PATH.exists() else 0.0
    if size_mb > MAX_FILE_MB:
        errors.append(f"FILE SIZE LIMIT: {SFT_PATH} is {size_mb:.2f} MB")

    for idx, row in enumerate(rows, start=1):
        missing = required - set(row.keys())
        if missing:
            errors.append(f"SFT row {idx}: missing keys {sorted(missing)}")
            continue
        rid = row["id"]
        if rid in seen_ids:
            errors.append(f"SFT row {idx}: duplicate id '{rid}'")
        seen_ids.add(rid)

        pillar = row["pillar"]
        if pillar not in EXPECTED_PILLARS:
            errors.append(f"SFT row {idx} ({rid}): unknown pillar '{pillar}'")
        pillar_counts[pillar] += 1

        messages = row["messages"]
        if not isinstance(messages, list) or len(messages) < 2:
            errors.append(f"SFT row {idx} ({rid}): messages must be a list of >=2 turns")
            continue

        roles = [m.get("role") for m in messages if isinstance(m, dict)]
        if "user" not in roles or "assistant" not in roles:
            errors.append(f"SFT row {idx} ({rid}): must contain user and assistant messages")
            continue

        for m_idx, msg in enumerate(messages):
            role = msg.get("role")
            content = str(msg.get("content", "")).strip()
            if role not in ("system", "user", "assistant"):
                errors.append(f"SFT row {idx} ({rid}) msg {m_idx}: invalid role '{role}'")
            if not content:
                errors.append(f"SFT row {idx} ({rid}) msg {m_idx}: empty content")
            wc = len(content.split())
            total_words += wc
            if role == "assistant" and wc < 10:
                errors.append(
                    f"SFT row {idx} ({rid}) msg {m_idx}: assistant answer too short ({wc} words)"
                )

        first_user = next(
            (str(m.get("content", "")) for m in messages if m.get("role") == "user"), ""
        )
        norm = normalize_prompt(first_user)
        if norm in seen_prompts:
            errors.append(f"SFT row {idx} ({rid}): duplicate first user prompt: '{first_user}'")
        seen_prompts.add(norm)

    for p in EXPECTED_PILLARS:
        if pillar_counts[p] == 0:
            errors.append(f"SFT missing coverage for pillar '{p}'")

    return errors, pillar_counts, total_words, seen_prompts


def validate_eval(rows: List[dict]) -> Tuple[List[str], Counter, int, Dict[str, str]]:
    errors: List[str] = []
    required = {"id", "pillar", "question", "expected_keywords", "reference_answer"}
    pillar_counts: Counter = Counter()
    total_words = 0
    seen_ids: Set[str] = set()
    norm_to_raw: Dict[str, str] = {}

    for idx, row in enumerate(rows, start=1):
        missing = required - set(row.keys())
        if missing:
            errors.append(f"Eval row {idx}: missing keys {sorted(missing)}")
            continue
        rid = row["id"]
        if rid in seen_ids:
            errors.append(f"Eval row {idx}: duplicate id '{rid}'")
        seen_ids.add(rid)

        pillar = row["pillar"]
        if pillar not in EXPECTED_PILLARS:
            errors.append(f"Eval row {idx} ({rid}): unknown pillar '{pillar}'")
        pillar_counts[pillar] += 1

        q = str(row["question"]).strip()
        ref = str(row["reference_answer"]).strip()
        kws = row["expected_keywords"]
        if len(q.split()) < 3:
            errors.append(f"Eval row {idx} ({rid}): question too short")
        if len(ref.split()) < 6:
            errors.append(f"Eval row {idx} ({rid}): reference_answer too short")
        if not isinstance(kws, list) or len(kws) < 2 or not all(str(k).strip() for k in kws):
            errors.append(f"Eval row {idx} ({rid}): expected_keywords must have >=2 items")

        norm = normalize_prompt(q)
        if norm in norm_to_raw:
            errors.append(f"Eval row {idx} ({rid}): duplicate question '{q}'")
        norm_to_raw[norm] = q
        total_words += len(q.split()) + len(ref.split())

    for p in EXPECTED_PILLARS:
        if pillar_counts[p] == 0:
            errors.append(f"Eval missing coverage for pillar '{p}'")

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
    cpt_file_summaries: List[str] = []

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
        cpt_file_summaries.append(
            f"  - {str(cpt_path):<42} {len(rows):>6} passages | {c_words:>9,} words | ~{est_tokens(c_words):>10,} tokens | {mb:>5.2f} MB"
        )

    for p in EXPECTED_PILLARS:
        if cpt_counts[p] == 0:
            all_errors.append(f"CPT (combined) missing coverage for pillar '{p}'")

    sft_rows, err = load_jsonl(SFT_PATH)
    all_errors.extend(err)
    eval_rows, err = load_jsonl(EVAL_PATH)
    all_errors.extend(err)

    sft_err, sft_counts, sft_words, sft_prompts = (
        validate_sft(sft_rows) if sft_rows else ([], Counter(), 0, set())
    )
    eval_err, eval_counts, eval_words, eval_prompts = (
        validate_eval(eval_rows) if eval_rows else ([], Counter(), 0, {})
    )
    all_errors.extend(sft_err + eval_err)

    leakage = sft_prompts.intersection(eval_prompts.keys())
    for norm in sorted(leakage):
        all_errors.append(f"TRAIN/EVAL LEAKAGE detected for prompt: '{eval_prompts[norm]}'")

    sft_kb = SFT_PATH.stat().st_size / 1024 if SFT_PATH.exists() else 0.0
    eval_kb = EVAL_PATH.stat().st_size / 1024 if EVAL_PATH.exists() else 0.0

    print("=" * 92)
    print("SRI-LANKA-GPT DATASET VALIDATION REPORT")
    print("=" * 92)
    print(f"CPT Files ({len(cpt_files)}):")
    for line in cpt_file_summaries:
        print(line)
    print(
        f"CPT TOTAL:                                   {total_cpt_rows:>6} passages | "
        f"{total_cpt_words:>9,} words | ~{est_tokens(total_cpt_words):>10,} tokens | {total_cpt_mb:>5.2f} MB"
    )
    print("-" * 92)
    print(
        f"SFT  ({str(SFT_PATH):<38}) {len(sft_rows):>6} convos   | "
        f"{sft_words:>9,} words | ~{est_tokens(sft_words):>10,} tokens | {sft_kb:>5.1f} KB"
    )
    print(
        f"Eval ({str(EVAL_PATH):<38}) {len(eval_rows):>6} items    | "
        f"{eval_words:>9,} words | ~{est_tokens(eval_words):>10,} tokens | {eval_kb:>5.1f} KB"
    )
    print(f"Train/Eval prompt leakage: {len(leakage)}")
    print(f"Max single-file GitHub guard: {MAX_FILE_MB:.0f} MB")
    print("-" * 92)
    print(f"{'Pillar':<28} {'CPT':>10} {'SFT':>8} {'Eval':>8}")
    print("-" * 92)
    for pillar in EXPECTED_PILLARS:
        print(
            f"{pillar:<28} {cpt_counts[pillar]:>10} {sft_counts[pillar]:>8} {eval_counts[pillar]:>8}"
        )
    print("=" * 92)

    if all_errors:
        print(f"\nFAILED with {len(all_errors)} error(s):")
        for e in all_errors[:50]:
            print(f"  [ERROR] {e}")
        if len(all_errors) > 50:
            print(f"  ... and {len(all_errors) - 50} more errors.")
        return 1

    print("\nPASSED: All checks succeeded (0 errors, 0 leakage, 10/10 pillars covered).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
