#!/usr/bin/env python3
"""AI-judge layer on top of the keyword grader (V6 Phase 0).

Two steps, so any judge can be used (Claude subagents today, an API backend later):

  1. export: pick every keyword miss plus a seeded 25% sample of keyword passes
     and write them to a batch file for the judge.
       python scripts/judge_eval.py export \
           --report data/eval/reports/eval_full_qwen3-4b_v5.json \
           --out data/eval/judge/qwen3-4b_v5_batch.jsonl

  2. merge: read the judge's verdicts (one JSON per line:
     {"id": ..., "verdict": "CORRECT"|"PARTIAL"|"WRONG", "reason": "..."})
     and report strict keyword accuracy next to judged accuracy.
       python scripts/judge_eval.py merge \
           --batch data/eval/judge/qwen3-4b_v5_batch.jsonl \
           --verdicts data/eval/judge/qwen3-4b_v5_verdicts.jsonl \
           --out data/eval/reports/judged_qwen3-4b_v5.json

Judged accuracy counts CORRECT as a pass. PARTIAL and WRONG fail.
Unsampled keyword passes are assumed correct ("judged"). An "adjusted" figure
also applies the error rate found in the sampled passes to the unsampled ones.

Judge rubric (give this to the judge with each batch):
  CORRECT = the answer states the gold fact (any wording) and adds no wrong
            claim that matters to the question; for a false-premise question it
            rejects the premise and gives the right fact.
  PARTIAL = the core fact is right but the answer is incomplete, hedged, or also
            contains a clear factual error.
  WRONG   = the core fact is wrong or missing, or a false premise is accepted.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from grading import score_answer  # noqa: E402

ITEM_FILES = [
    ROOT / "data/eval/sri_lanka_eval.jsonl",
    ROOT / "data/eval/sri_lanka_eval_v2.jsonl",
    ROOT / "data/eval/sri_lanka_eval_v3.jsonl",
    ROOT / "data/sft/sri_lanka_dev_qa.jsonl",
]
VERDICTS = {"CORRECT", "PARTIAL", "WRONG"}


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_items() -> dict[str, dict]:
    return {it["id"]: it for p in ITEM_FILES if p.exists() for it in load_jsonl(p)}


def gold_text(item: dict) -> str:
    groups = item.get("required_concepts") or [[k] for k in item.get("expected_keywords", [])]
    return " | ".join("/".join(g) for g in groups)


def cmd_export(args: argparse.Namespace) -> None:
    items = load_items()
    rows = json.loads(Path(args.report).read_text(encoding="utf-8"))["items"]
    rng = random.Random(args.seed)
    batch = []
    for r in rows:
        item = items.get(r["id"])
        if item is None:
            continue
        kw_pass = bool(score_answer(item, r["answer"])["strict_pass"])
        if kw_pass and rng.random() >= args.pass_sample:
            continue
        batch.append({
            "id": r["id"],
            "category": item.get("category", ""),
            "question": item.get("question", ""),
            "gold_concepts": gold_text(item),
            "reference_answer": item.get("reference_answer", ""),
            "answer": r["answer"],
            "keyword_pass": kw_pass,
        })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for b in batch:
            f.write(json.dumps(b, ensure_ascii=False) + "\n")
    meta = {
        "report": str(Path(args.report).resolve().relative_to(ROOT)),
        "total_items": sum(1 for r in rows if r["id"] in items),
        "keyword_passes": sum(1 for r in rows if r["id"] in items
                              and score_answer(items[r["id"]], r["answer"])["strict_pass"]),
        "pass_sample": args.pass_sample,
        "seed": args.seed,
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    misses = sum(not b["keyword_pass"] for b in batch)
    print(f"batch {out.name}: {len(batch)} items ({misses} misses, {len(batch) - misses} sampled passes)")


def cmd_merge(args: argparse.Namespace) -> None:
    batch = load_jsonl(Path(args.batch))
    meta = json.loads(Path(args.batch).with_suffix(".meta.json").read_text(encoding="utf-8"))
    verdicts = {v["id"]: v for v in load_jsonl(Path(args.verdicts))}
    missing = [b["id"] for b in batch if b["id"] not in verdicts]
    bad = [v for v in verdicts.values() if v.get("verdict") not in VERDICTS]
    if missing or bad:
        sys.exit(f"incomplete verdicts: {len(missing)} missing, {len(bad)} invalid")

    total, kw_passes = meta["total_items"], meta["keyword_passes"]
    sampled_passes = [b for b in batch if b["keyword_pass"]]
    misses = [b for b in batch if not b["keyword_pass"]]
    bad_passes = [b for b in sampled_passes if verdicts[b["id"]]["verdict"] != "CORRECT"]
    rescued = [b for b in misses if verdicts[b["id"]]["verdict"] == "CORRECT"]

    judged = kw_passes - len(bad_passes) + len(rescued)
    pass_err = len(bad_passes) / len(sampled_passes) if sampled_passes else 0.0
    unsampled = kw_passes - len(sampled_passes)
    adjusted = judged - pass_err * unsampled

    # Lenient view: PARTIAL (core fact right, side error or incomplete) also passes.
    len_bad = [b for b in sampled_passes if verdicts[b["id"]]["verdict"] == "WRONG"]
    len_rescued = [b for b in misses if verdicts[b["id"]]["verdict"] != "WRONG"]
    lenient = kw_passes - len(len_bad) + len(len_rescued)
    len_err = len(len_bad) / len(sampled_passes) if sampled_passes else 0.0
    lenient_adj = lenient - len_err * unsampled

    by_cat: dict[str, Counter] = defaultdict(Counter)
    for b in batch:
        by_cat[b["category"]][verdicts[b["id"]]["verdict"]] += 1

    summary = {
        **meta,
        "strict_keyword_pct": round(100 * kw_passes / total, 2),
        "judged_passed": judged,
        "judged_pct": round(100 * judged / total, 2),
        "adjusted_judged_pct": round(100 * adjusted / total, 2),
        "sampled_pass_error_rate": round(pass_err, 3),
        "lenient_pct": round(100 * lenient / total, 2),
        "adjusted_lenient_pct": round(100 * lenient_adj / total, 2),
        "misses_rescued_by_judge": [b["id"] for b in rescued],
        "passes_rejected_by_judge": [b["id"] for b in bad_passes],
        "verdicts_by_category": {k: dict(v) for k, v in by_cat.items()},
    }
    Path(args.out).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"strict {summary['strict_keyword_pct']}% | judged {summary['judged_pct']}% "
          f"| adjusted {summary['adjusted_judged_pct']}% "
          f"| lenient {summary['lenient_pct']}% (adj {summary['adjusted_lenient_pct']}%) "
          f"(rescued {len(rescued)}, rejected {len(bad_passes)}/{len(sampled_passes)} sampled passes)")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--report", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--pass-sample", type=float, default=0.25)
    e.add_argument("--seed", type=int, default=20270101)
    m = sub.add_parser("merge")
    m.add_argument("--batch", required=True)
    m.add_argument("--verdicts", required=True)
    m.add_argument("--out", required=True)
    args = ap.parse_args()
    cmd_export(args) if args.cmd == "export" else cmd_merge(args)


if __name__ == "__main__":
    main()
