#!/usr/bin/env python3
"""
Build the Round 2 SFT dataset (data/sft/sri_lanka_sft_round2.jsonl) combining:
  - User UI feedback corrections (data/sft/sri_lanka_feedback_sft.jsonl, 4x weight)
  - Curated seed conversations   (data/sft/sri_lanka_seed_sft.jsonl, 2x weight)
  - Grounded Wikipedia Overview Q&A pairs from core corpus + top expanded articles

Strictly deduplicates normalized prompts against data/eval/sri_lanka_eval.jsonl
so held-out evaluation remains 0% leaked.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

SYSTEM_PROMPT = (
    "You are SRI-LANKA-GPT, a knowledgeable, accurate, and friendly expert on "
    "Sri Lanka — covering its history, geography, cuisine, culture, festivals, "
    "religions, UNESCO landmarks, wildlife, languages, society, economy, and "
    "governance. Answer clearly and directly from your knowledge without tool "
    "calling. When asked non-Sri-Lanka questions, answer helpfully and normally."
)

FEEDBACK_PATH = Path("data/sft/sri_lanka_feedback_sft.jsonl")
SEED_PATH = Path("data/sft/sri_lanka_seed_sft.jsonl")
CORE_CPT_PATH = Path("data/cpt/sri_lanka_corpus.jsonl")
EXP_CPT_PATH = Path("data/cpt/sri_lanka_wiki_expanded.jsonl")
EVAL_PATH = Path("data/eval/sri_lanka_eval.jsonl")
OUT_PATH = Path("data/sft/sri_lanka_sft_round2.jsonl")

QUESTION_TEMPLATES = [
    "Tell me about {title}.",
    "What is {title}?",
    "Give me a concise overview of {title} in Sri Lanka.",
    "Can you explain {title}?",
]


def norm(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text)


def load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def extract_clean_answer(raw_text: str, max_sentences: int = 4, max_words: int = 120) -> str:
    # Strip the leading "# Title — Section" header line
    body = re.sub(r"^#[^\n]+\n+", "", raw_text.strip())
    body = re.sub(r"\s+", " ", body).strip()
    # Split on sentence boundaries
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z])", body)
    chosen: List[str] = []
    total_w = 0
    for s in sents:
        s = s.strip()
        if not s or len(s.split()) < 5:
            continue
        w = len(s.split())
        if chosen and total_w + w > max_words:
            break
        chosen.append(s)
        total_w += w
        if len(chosen) >= max_sentences:
            break
    ans = " ".join(chosen).strip()
    return ans


def make_wiki_qa(rows: List[dict], seen_titles: Set[str], blocked_prompts: Set[str], max_items: int, rng: random.Random) -> List[dict]:
    out: List[dict] = []
    for row in rows:
        if len(out) >= max_items:
            break
        if row.get("section") != "Overview":
            continue
        title = str(row.get("title", "")).strip()
        if not title or title.lower() in seen_titles:
            continue
        if title.lower().startswith("list of "):
            continue
        ans = extract_clean_answer(str(row.get("text", "")), max_sentences=4, max_words=115)
        if len(ans.split()) < 22:
            continue
        # Clean parenthetical disambiguation for natural question wording if helpful
        q_title = re.sub(r"\s*\((?:Sri Lanka|province|district|river|king|bird)\)\s*$", "", title, flags=re.IGNORECASE).strip()
        template = rng.choice(QUESTION_TEMPLATES)
        question = template.format(title=q_title)
        nq = norm(question)
        if nq in blocked_prompts:
            continue
        seen_titles.add(title.lower())
        blocked_prompts.add(nq)
        out.append(
            {
                "id": f"wiki_r2__{row['id']}",
                "pillar": row["pillar"],
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": ans},
                ],
            }
        )
    return out


def main() -> int:
    rng = random.Random(42)

    eval_rows = load_jsonl(EVAL_PATH)
    eval_prompts = {norm(r["question"]) for r in eval_rows if r.get("question")}
    print(f"Blocked {len(eval_prompts)} held-out eval prompts (0% leakage guard).")

    feedback_rows = load_jsonl(FEEDBACK_PATH)
    seed_rows = load_jsonl(SEED_PATH)
    core_cpt = load_jsonl(CORE_CPT_PATH)
    exp_cpt = load_jsonl(EXP_CPT_PATH)

    records: List[dict] = []
    blocked_prompts: Set[str] = set(eval_prompts)
    seen_wiki_titles: Set[str] = set()

    # 1. User feedback corrections (weight 4x so user fixes stick strongly)
    fb_kept = 0
    for row in feedback_rows:
        msgs = row.get("messages", [])
        first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        if not first_user or norm(first_user) in eval_prompts:
            continue
        blocked_prompts.add(norm(first_user))
        fb_kept += 1
        for rep in range(1, 5):
            r_copy = dict(row)
            r_copy["id"] = f"{row['id']}__w{rep}"
            records.append(r_copy)

    # 2. Curated seed conversations (weight 2x)
    seed_kept = 0
    for row in seed_rows:
        msgs = row.get("messages", [])
        first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        if not first_user or norm(first_user) in eval_prompts:
            continue
        blocked_prompts.add(norm(first_user))
        seed_kept += 1
        for rep in range(1, 3):
            r_copy = dict(row)
            r_copy["id"] = f"{row['id']}__w{rep}"
            records.append(r_copy)

    # 3. Grounded Wikipedia Overview Q&A pairs (core 170 articles + up to 120 balanced expanded)
    core_qa = make_wiki_qa(core_cpt, seen_wiki_titles, blocked_prompts, max_items=170, rng=rng)
    # Shuffle expanded CPT deterministically before picking ~120 diverse articles
    exp_overviews = [r for r in exp_cpt if r.get("section") == "Overview"]
    rng.shuffle(exp_overviews)
    exp_qa = make_wiki_qa(exp_overviews, seen_wiki_titles, blocked_prompts, max_items=120, rng=rng)

    records.extend(core_qa)
    records.extend(exp_qa)

    # Final strict leakage verification
    leak_hits = 0
    for r in records:
        first_user = next((m.get("content", "") for m in r.get("messages", []) if m.get("role") == "user"), "")
        if norm(first_user) in eval_prompts:
            leak_hits += 1
    if leak_hits > 0:
        raise RuntimeError(f"Leakage detected: {leak_hits} prompts matched eval set!")

    rng.shuffle(records)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    pillar_counts = Counter(r["pillar"] for r in records)
    size_kb = OUT_PATH.stat().st_size / 1024
    print(
        f"Built {len(records)} Round 2 SFT examples ({size_kb:.1f} KB) -> {OUT_PATH}\n"
        f"  - Feedback corrections: {fb_kept} unique x 4 = {fb_kept * 4}\n"
        f"  - Curated seed convos : {seed_kept} unique x 2 = {seed_kept * 2}\n"
        f"  - Core Wikipedia Q&A  : {len(core_qa)}\n"
        f"  - Expanded Wiki Q&A   : {len(exp_qa)}\n"
        f"  - Eval leakage        : {leak_hits}"
    )
    print("\nBreakdown by pillar:")
    for p, cnt in sorted(pillar_counts.items()):
        print(f"  {p:<28} {cnt:>4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
