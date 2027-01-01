#!/usr/bin/env python3
"""
Regrade saved V5 model answers with scripts/grading.py (no model, no GPU).

"Old" is the strict_pass recorded in the saved report; "new" is the shared grader
on the same answer text with the current eval files.

Usage:
  python scripts/rescore_saved.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from grading import score_answer

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "data" / "eval"
REPORTS_DIR = EVAL_DIR / "reports"
EVAL_FILES = [EVAL_DIR / "sri_lanka_eval.jsonl", EVAL_DIR / "sri_lanka_eval_v2.jsonl"]
DEV_PATH = ROOT / "data" / "sft" / "sri_lanka_dev_qa.jsonl"
SAVED = {
    "qwen3-4b": REPORTS_DIR / "eval_full_qwen3-4b_v5.json",
    "qwen3-1.7b": REPORTS_DIR / "eval_full_qwen3-1.7b_v5.json",
}
OUT_JSON = REPORTS_DIR / "rescore_v5_grading_v6.json"


def load_jsonl(path: Path) -> list:
    return [json.loads(s) for s in path.read_text(encoding="utf-8").split("\n") if s.strip()]


def rescore(rows: list, items: dict) -> dict:
    by_category = defaultdict(lambda: {"old": 0, "new": 0, "total": 0})
    fail_to_pass, pass_to_fail, still_failing = [], [], []
    for row in rows:
        old = bool(row["strict_pass"])
        new = score_answer(items[row["id"]], row["answer"])["strict_pass"]
        cat = by_category[row.get("category", "v1_core")]
        cat["total"] += 1
        cat["old"] += old
        cat["new"] += new
        if new and not old:
            fail_to_pass.append(row["id"])
        if old and not new:
            pass_to_fail.append(row["id"])
        if not new:
            still_failing.append(row["id"])
    return {
        "total": len(rows),
        "old_passed": sum(c["old"] for c in by_category.values()),
        "new_passed": sum(c["new"] for c in by_category.values()),
        "by_category": dict(sorted(by_category.items())),
        "fail_to_pass": fail_to_pass,
        "pass_to_fail": pass_to_fail,
        "still_failing": still_failing,
    }


def show(label: str, r: dict) -> None:
    n = r["total"]
    print(f"\n=== {label}: old {r['old_passed']}/{n} ({r['old_passed'] / n:.1%}) "
          f"-> new {r['new_passed']}/{n} ({r['new_passed'] / n:.1%})")
    for cat, c in r["by_category"].items():
        print(f"  {cat:<22} {c['old']:>3} -> {c['new']:>3} / {c['total']}")
    for key in ("fail_to_pass", "pass_to_fail"):
        print(f"  {key} ({len(r[key])}): {', '.join(r[key]) or '-'}")


def main() -> int:
    items = {it["id"]: it for path in EVAL_FILES for it in load_jsonl(path)}
    dev = {it["id"]: it for it in load_jsonl(DEV_PATH)}
    out = {"grader": "scripts/grading.py", "models": {}}
    dev_found = False
    for model, path in SAVED.items():
        rows = json.loads(path.read_text(encoding="utf-8"))["items"]
        dev_rows = [r for r in rows if r["id"] in dev]
        result = {"eval_200": rescore([r for r in rows if r["id"] in items], items)}
        show(f"{model} eval-200", result["eval_200"])
        if dev_rows:
            dev_found = True
            result["dev_80"] = rescore(dev_rows, dev)
            show(f"{model} dev-80", result["dev_80"])
        out["models"][model] = result
    if not dev_found:
        print("\nNo dev-80 answers are saved in these reports; dev-80 was not rescored.")
    out["dev_80_answers_found"] = dev_found
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
