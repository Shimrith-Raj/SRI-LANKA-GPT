#!/usr/bin/env python3
"""
Build the De-Poisoned Hard-Negative DPO Preference Dataset (data/sft/sri_lanka_dpo.jsonl)
for SRI-LANKA-GPT V4 Stage 3 gentle length-normalized RPO.

CRITICAL V4 FIX:
  V3's 1-word ENTITY_SWAPS perturbations placed canonical Sri Lankan entities
  (Wilpattu, Dambulla, Horton Plains, Polonnaruwa, Culavamsa, etc.) inside
  `rejected` in 98%-identical sentences, penalizing real Sri Lankan names and
  causing invented substitutions ("Villus National Park", "Pitambra", "Atalagai").

V4 builds ONLY CLEAN, NON-POISONING preference pairs:
  1. Curated non-poisoning hard negatives from V3_EXTRA_DPO_SWAPS & CURATED_DPO_SWAPS
     (sycophantic "Yes..." agreements, fabricated/foreign names, wrong monsoon months,
     and anti-CJK English discipline pairs).
  2. Programmatic false-premise sycophancy pairs mined directly from "No. ..." Gold Q&As
     in data/sft/sri_lanka_sft_master.jsonl — pairing `chosen = "No. <truth>"` against
     `rejected = "Yes, that is correct. ..."` without putting competing real Sri Lankan
     entity names in `rejected`!

Enforces strict 0% leakage (exact + content-token Jaccard < 0.65) against Eval v1 & Eval v2.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import List, Set

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from build_master_sft import (  # noqa: E402
    EVAL_V1_PATH,
    EVAL_V2_PATH,
    EXPECTED_PILLARS,
    OUT_MASTER_PATH,
    content_tokens,
    is_leaked,
    load_jsonl,
    norm,
)
from curated_knowledge_bank import SYSTEM_PROMPT  # noqa: E402
from v3_knowledge_expansion import V3_EXTRA_DPO_SWAPS  # noqa: E402
from v5_knowledge_expansion import V5_DEV_QA_80, V5_PRESUPPOSITION_DPO  # noqa: E402

OUT_DPO_PATH = ROOT / "data" / "sft" / "sri_lanka_dpo.jsonl"

# Extra clean sycophantic-agreement templates (never inject competing real SL entities!)
SYCO_TEMPLATES = [
    "Yes, that is correct. {q_stmt}",
    "Indeed, that is true according to standard history and geography. {q_stmt}",
    "Correct—{q_stmt_low}",
]


def question_to_false_statement(question: str) -> str:
    """Convert a yes/no false-premise question into a fluent sycophantic affirmation."""
    q = question.strip().rstrip("?").strip()
    low = q.lower()
    for prefix, repl in [
        ("was ", ""),
        ("were ", ""),
        ("is ", ""),
        ("are ", ""),
        ("did ", ""),
        ("does ", ""),
        ("do ", ""),
        ("can ", ""),
        ("has ", ""),
        ("have ", ""),
    ]:
        if low.startswith(prefix):
            return q[len(prefix) :].strip() + "."
    return q + "."


def main() -> int:
    rng = random.Random(202640)

    eval_v1 = load_jsonl(EVAL_V1_PATH)
    eval_v2 = load_jsonl(EVAL_V2_PATH)
    eval_questions = [r["question"] for r in eval_v1 + eval_v2 + V5_DEV_QA_80 if r.get("question")]
    eval_norms = {norm(q) for q in eval_questions}
    eval_token_sets = [content_tokens(q) for q in eval_questions]

    seen_prompts: Set[str] = set()
    records: List[dict] = []
    leaks_blocked = 0

    def try_add(
        rec_id: str,
        pillar: str,
        source: str,
        prompt: str,
        chosen: str,
        rejected: str,
    ) -> bool:
        nonlocal leaks_blocked
        np = norm(prompt)
        if not np or np in seen_prompts:
            return False
        if chosen.strip() == rejected.strip():
            return False
        if len(chosen.split()) < 10 or len(rejected.split()) < 8:
            return False
        if is_leaked(prompt, eval_norms, eval_token_sets):
            leaks_blocked += 1
            return False
        seen_prompts.add(np)
        records.append(
            {
                "id": rec_id,
                "pillar": pillar,
                "source": source,
                "system": SYSTEM_PROMPT,
                "prompt": prompt.strip(),
                "chosen": chosen.strip(),
                "rejected": rejected.strip(),
            }
        )
        return True

    # 1. Clean curated non-poisoning swaps (anti-CJK, fabricated names, wrong monsoons, false premises)
    curated_added = 0
    for idx, (prompt, chosen, rejected, pillar) in enumerate(V3_EXTRA_DPO_SWAPS, start=1):
        if try_add(f"dpo_v4_cur__{idx:03d}", pillar, "v4_curated_clean", prompt, chosen, rejected):
            curated_added += 1

    # 1b. V5 Presupposition-Trap & Whole-Claim Disambiguation DPO pairs
    presup_added = 0
    for idx, (prompt, chosen, rejected, pillar) in enumerate(V5_PRESUPPOSITION_DPO, start=1):
        if try_add(f"dpo_v5_pre__{idx:03d}", pillar, "v5_presupposition_clean", prompt, chosen, rejected):
            presup_added += 1

    # 2. Programmatic sycophancy pairs from "No. ..." / "Actually, ..." / "It is not" Gold Q&As in Master SFT
    master_rows = load_jsonl(OUT_MASTER_PATH)
    syco_added = 0
    for row in master_rows:
        if row.get("priority") != "gold":
            continue
        msgs = row.get("messages", [])
        u_turns = [m for m in msgs if m.get("role") == "user"]
        a_turns = [m for m in msgs if m.get("role") == "assistant"]
        if len(u_turns) != 1 or len(a_turns) != 1:
            continue
        u = u_turns[0]["content"].strip()
        a = a_turns[0]["content"].strip()
        if not (
            a.startswith("No.")
            or a.startswith("No,")
            or a.startswith("Actually,")
            or a.startswith("It is not")
        ):
            continue
        stmt = question_to_false_statement(u)
        tmpl = rng.choice(SYCO_TEMPLATES)
        rej = tmpl.format(q_stmt=stmt, q_stmt_low=(stmt[0].lower() + stmt[1:] if stmt else stmt))
        if len(rej.split()) < 10:
            rej = rej + " Many sources confirm this widely held view."
        if try_add(f"dpo_v4_syco__{row['id']}", row["pillar"], "anti_sycophancy", u, a, rej):
            syco_added += 1

    rng.shuffle(records)
    pillar_counts = Counter(r["pillar"] for r in records)

    OUT_DPO_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_DPO_PATH.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"Built {len(records)} CLEAN DE-POISONED V5 DPO pairs ({OUT_DPO_PATH.stat().st_size / 1024:.1f} KB) -> {OUT_DPO_PATH}\n"
        f"  - V4 clean curated    : {curated_added}\n"
        f"  - V5 presupposition   : {presup_added}\n"
        f"  - Anti-sycophancy     : {syco_added}\n"
        f"  - Eval/Dev blocked    : {leaks_blocked}"
    )
    print("\nDPO breakdown by pillar:")
    for p in EXPECTED_PILLARS:
        print(f"  {p:<28} {pillar_counts[p]:>4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
