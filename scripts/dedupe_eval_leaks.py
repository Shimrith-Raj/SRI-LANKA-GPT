#!/usr/bin/env python3
"""Remove training rows whose prompt near-duplicates a held-out eval/dev question.

Uses the same leak test as build_master_sft.is_leaked (normalised exact match,
content-token Jaccard >= 0.65, or difflib ratio >= 0.8). Rerun it after any
rebuild of the SFT/DPO files.

    python scripts/dedupe_eval_leaks.py            # report only
    python scripts/dedupe_eval_leaks.py --apply    # rewrite the files in place
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_master_sft import content_tokens, is_leaked, norm  # noqa: E402

HELD_OUT = [
    ROOT / "data/eval/sri_lanka_eval.jsonl",
    ROOT / "data/eval/sri_lanka_eval_v2.jsonl",
    ROOT / "data/eval/sri_lanka_eval_v3.jsonl",
    ROOT / "data/sft/sri_lanka_dev_qa.jsonl",
]
TRAIN_FILES = [
    ROOT / "data/sft/sri_lanka_sft_master.jsonl",
    ROOT / "data/sft/sri_lanka_sft_val.jsonl",
    ROOT / "data/sft/sri_lanka_seed_sft.jsonl",
    ROOT / "data/sft/sri_lanka_dpo.jsonl",
    ROOT / "data/sft/sri_lanka_politics_sft.jsonl",
    ROOT / "data/sft/sri_lanka_feedback_sft.jsonl",
]


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def row_prompt(row: dict) -> str:
    if row.get("prompt"):
        return row["prompt"]
    for m in row.get("messages", []):
        if m.get("role") == "user":
            return m.get("content", "")
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    held = [r for p in HELD_OUT if p.exists() for r in load_jsonl(p)]
    qs = [r["question"] for r in held if r.get("question")]
    eval_norms = {norm(q) for q in qs}
    eval_token_sets = [content_tokens(q) for q in qs]
    print(f"held-out questions: {len(qs)} from {sum(p.exists() for p in HELD_OUT)} files")

    total = 0
    for path in TRAIN_FILES:
        if not path.exists():
            continue
        rows = load_jsonl(path)
        keep, drop = [], []
        for r in rows:
            p = row_prompt(r)
            (drop if p and is_leaked(p, eval_norms, eval_token_sets) else keep).append(r)
        total += len(drop)
        print(f"{path.relative_to(ROOT)}: {len(drop)} leaked of {len(rows)}")
        for r in drop:
            print(f"   - {r.get('id', '?')}: {row_prompt(r)[:90]}")
        if args.apply and drop:
            with path.open("w", encoding="utf-8", newline="\n") as f:
                for r in keep:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"total leaked rows: {total}{' (removed)' if args.apply else ' (report only)'}")


if __name__ == "__main__":
    main()
