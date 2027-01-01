#!/usr/bin/env python3
"""
Assemble V6 training files from an unzipped datagen `out/` folder (see colab_datagen_v6.py).

Only items with a PASS verdict are used. Every question is run through the eval leak filter.

  python scripts/assemble_v6_data.py --in <unzipped out folder> [--out-dir data]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from build_master_sft import content_tokens, is_leaked, norm  # noqa: E402
from colab_datagen_v6 import collect_items, read_jsonl  # noqa: E402
from curated_knowledge_bank import SYSTEM_PROMPT  # noqa: E402

EVAL_FILES = [
    ROOT / "data/eval/sri_lanka_eval.jsonl",
    ROOT / "data/eval/sri_lanka_eval_v2.jsonl",
    ROOT / "data/eval/sri_lanka_eval_v3.jsonl",
    ROOT / "data/sft/sri_lanka_dev_qa.jsonl",
]
QA_SHARE = 0.22  # share of CPT rows that are "Question: ... Answer: ..."


class LeakFilter:
    def __init__(self):
        questions = []
        for path in EVAL_FILES:
            if not path.exists():
                raise FileNotFoundError(f"Leak filter needs {path}")
            questions += [r["question"] for r in read_jsonl(path)]
        self.norms = [(len(n), n) for n in {norm(q) for q in questions}]
        self.tokens = [content_tokens(q) for q in questions]
        self.by_len: dict[int, set[str]] = {}
        self.cache: dict[str, bool] = {}
        print(f"Leak filter: {len(questions)} eval/dev questions")

    def leaked(self, question: str) -> bool:
        if question not in self.cache:
            length = len(norm(question))
            # difflib ratio >= 0.8 is impossible unless 2*min/(sum) >= 0.8, so this loses nothing.
            if length not in self.by_len:
                self.by_len[length] = {
                    n for ln, n in self.norms if 2 * min(ln, length) >= 0.8 * (ln + length)
                }
            self.cache[question] = is_leaked(question, self.by_len[length], self.tokens)
        return self.cache[question]


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="in_dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--facts", type=Path, default=ROOT / "data/facts/fact_bank.jsonl")
    ap.add_argument("--drop-ids", type=Path, nargs="*", default=[],
                    help="text files of item ids to drop (one per line), e.g. a data check's failed_ids.txt")
    args = ap.parse_args()
    drop_ids: set[str] = set()
    for p in args.drop_ids:
        drop_ids |= {ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()}

    facts = {f["id"]: f for f in read_jsonl(args.facts)}
    verdicts = {r["id"]: r["verdict"] for r in read_jsonl(args.in_dir / "verify.jsonl")}
    items = collect_items(args.in_dir)
    if not items or not verdicts:
        print(f"Nothing to assemble: {len(items)} items, {len(verdicts)} verdicts in {args.in_dir}", file=sys.stderr)
        return 1
    unverified = sum(i["id"] not in verdicts for i in items)
    failed = sum(verdicts.get(i["id"]) == "FAIL" for i in items)
    items = [i for i in items if verdicts.get(i["id"]) == "PASS"]
    print(f"Items: {len(items)} passed, {failed} failed, {unverified} unverified (both dropped)")
    if drop_ids:
        before = len(items)
        items = [i for i in items if i["id"] not in drop_ids]
        print(f"Dropped by --drop-ids: {before - len(items)} of {len(drop_ids)} listed ids")
    styles = {r["id"]: r["style"] for r in read_jsonl(args.in_dir / "rewrite.jsonl")}

    leak = LeakFilter()
    dropped: Counter = Counter()
    seen_q: set[str] = set()
    cpt, qa, short_rows, fp_rows = [], [], [], []
    covered: set[str] = set()

    for it in items:
        fact = facts[it["fact_ids"][0]]
        if it["kind"] in ("rewrite", "pairs"):
            entities = [facts[i]["entity"] for i in it["fact_ids"]]
            cpt.append({
                "id": f"v6_{it['id']}",
                "pillar": fact["pillar"],
                "title": " / ".join(entities),
                "section": styles.get(it["id"], "entity_pair"),
                "text": it["text"],
            })
            covered.update(it["fact_ids"])
            continue
        question = it["question"]
        if leak.leaked(question):
            dropped[it["kind"]] += 1
            continue
        if norm(question) in seen_q:
            dropped[f"duplicate_{it['kind']}"] += 1
            continue
        seen_q.add(norm(question))
        row = {
            "id": f"v6_{it['id']}",
            "pillar": fact["pillar"],
            "priority": "v6_short" if it["kind"] == "short_sft" else "v6_fp",
            "upsample": 1,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
                {"role": "assistant", "content": it["text"]},
            ],
        }
        covered.update(it["fact_ids"])
        if it["kind"] == "short_sft":
            short_rows.append(row)
            qa.append({
                "id": f"v6_qa_{it['id']}",
                "pillar": fact["pillar"],
                "title": fact["entity"],
                "section": "qa",
                "text": f"Question: {question} Answer: {it['text']}",
            })
        else:
            fp_rows.append(row)

    rng = random.Random(2026)
    n_pass = len(cpt)
    want = round(n_pass * QA_SHARE / (1 - QA_SHARE))
    rng.shuffle(qa)
    mixed = qa[:want]
    if len(mixed) < want:  # not enough distinct Q&A: repeat each at most once more
        mixed += [{**r, "id": r["id"] + "_r2"} for r in qa[: want - len(mixed)]]
    cpt += mixed
    rng.shuffle(cpt)

    outputs = [
        (args.out_dir / "cpt/sri_lanka_v6_paraphrase_cpt.jsonl", cpt),
        (args.out_dir / "sft/sri_lanka_v6_short_sft.jsonl", short_rows),
        (args.out_dir / "sft/sri_lanka_v6_fp_sft.jsonl", fp_rows),
    ]
    print(f"Dropped by leak/duplicate filter: {dict(dropped) or 'none'}")
    for path, rows in outputs:
        write(path, rows)
        chars = sum(
            len(r["text"]) if "text" in r else sum(len(m["content"]) for m in r["messages"]) for r in rows
        )
        print(f"{len(rows):>7} rows  ~{chars // 4:>10,} tokens  {path}")
    share = 100 * len(mixed) / len(cpt) if cpt else 0.0
    print(f"CPT Q&A share: {share:.1f}% ({len(mixed)} Q&A, {max(0, len(mixed) - len(qa))} repeated)")
    print(f"Facts covered: {len(covered)}/{len(facts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
