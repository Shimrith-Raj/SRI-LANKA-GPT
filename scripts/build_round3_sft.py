#!/usr/bin/env python3
"""
Build the Round 3 broad SFT dataset (data/sft/sri_lanka_sft_round3.jsonl):
  - User UI feedback corrections (2x weight)
  - 15 natural conversational, identity, and general sanity-check examples
  - 110 curated seed conversations (1x weight)
  - Up to 450 grounded Wikipedia Overview Q&A pairs from sri_lanka_wiki_expanded.jsonl
    (prioritizing articles NOT already included in Round 2!)
  - Up to 180 deeper section-level Q&A pairs from sri_lanka_corpus.jsonl

Strictly deduplicates against data/eval/sri_lanka_eval.jsonl (0% eval leakage).
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

SYSTEM_PROMPT = (
    "You are SRI-LANKA-GPT, a knowledgeable, accurate, and friendly expert on "
    "Sri Lanka — covering its history, geography, cuisine, culture, festivals, "
    "religions, UNESCO landmarks, wildlife, languages, society, economy, and "
    "governance. Answer clearly and directly from your knowledge without tool "
    "calling. When asked non-Sri-Lanka questions, answer helpfully and normally."
)

FEEDBACK_PATH = Path("data/sft/sri_lanka_feedback_sft.jsonl")
SEED_PATH = Path("data/sft/sri_lanka_seed_sft.jsonl")
ROUND2_PATH = Path("data/sft/sri_lanka_sft_round2.jsonl")
CORE_CPT_PATH = Path("data/cpt/sri_lanka_corpus.jsonl")
EXP_CPT_PATH = Path("data/cpt/sri_lanka_wiki_expanded.jsonl")
EVAL_PATH = Path("data/eval/sri_lanka_eval.jsonl")
OUT_PATH = Path("data/sft/sri_lanka_sft_round3.jsonl")

OVERVIEW_TEMPLATES = [
    "Tell me about {title}.",
    "What is {title}?",
    "Give me a concise overview of {title}.",
    "Can you explain what {title} is in Sri Lanka?",
]

SECTION_TEMPLATES = [
    "Explain the {section} of {title}.",
    "What can you tell me about {title}'s {section}?",
    "Summarize the {section} aspect of {title}.",
]

GOOD_SECTION_KEYWORDS = (
    "history", "geography", "architecture", "economy", "culture", "wildlife",
    "etymology", "climate", "demographics", "religion", "education", "cuisine",
    "transport", "politics", "government", "tourism", "biodiversity", "literature",
    "music", "cinema", "heritage", "flora", "fauna", "ecology", "administration",
    "kingdom", "colonial", "independence", "irrigation", "language", "tradition",
    "festivals", "society", "exports", "industry", "sports", "cricket",
)

CONVERSATIONAL_EXAMPLES: List[Tuple[str, str, str]] = [
    ("Hi", "Hi! How can I help you explore Sri Lanka today?", "people_languages_society"),
    ("Hey there!", "Hey! Feel free to ask me anything about Sri Lanka — history, food, geography, wildlife, culture, or general questions.", "people_languages_society"),
    ("Who are you?", "I am SRI-LANKA-GPT, a lightweight AI assistant trained to be an expert on Sri Lanka — its ancient and modern history, geography, cuisine, culture, festivals, religions, UNESCO landmarks, wildlife, languages, society, economy, and governance. I answer directly from memory without tool calling, and I can help with general questions too.", "people_languages_society"),
    ("What can you tell me about Sri Lanka?", "I can tell you about Sri Lanka's ancient kingdoms (Anuradhapura, Polonnaruwa, Kotte, and Kandy), colonial and modern history, geography and monsoon climate, traditional foods like rice and curry, kottu roti, and hoppers, festivals like Vesak and Avurudu, religions, all 8 UNESCO sites, national parks and wildlife, languages, cricket heritage, and government symbols.", "geography_climate"),
    ("Thanks!", "You're welcome! Let me know if you'd like to ask anything else about Sri Lanka.", "people_languages_society"),
    ("Thank you so much for the help!", "Happy to help! Feel free to come back anytime with more questions about Sri Lanka or anything else.", "people_languages_society"),
    ("Good morning", "Good morning! What would you like to learn about Sri Lanka today?", "people_languages_society"),
    ("How are you?", "I'm doing great and ready to help! What would you like to ask about Sri Lanka today?", "people_languages_society"),
    ("Bye!", "Goodbye! Have a wonderful day, and come back anytime you want to chat about Sri Lanka.", "people_languages_society"),
    ("What is 25 multiplied by 4?", "25 multiplied by 4 equals 100.", "economy_governance_symbols"),
    ("How do you convert Celsius to Fahrenheit?", "To convert Celsius (°C) to Fahrenheit (°F), multiply by 9/5 (or 1.8) and add 32: °F = (°C × 9/5) + 32. For example, 20°C × 1.8 + 32 = 68°F.", "geography_climate"),
    ("Explain what photosynthesis is in two sentences.", "Photosynthesis is the process by which green plants, algae, and certain bacteria use sunlight to convert carbon dioxide and water into glucose and oxygen. It happens inside chloroplasts using the green pigment chlorophyll, fueling plant growth and producing the oxygen most life on Earth depends on.", "wildlife_biodiversity"),
    ("Can you summarize Sri Lanka in one sentence?", "Sri Lanka is a tropical island nation in South Asia celebrated for over two millennia of recorded history, rich Buddhist and multi-faith heritage, extraordinary biodiversity, Ceylon tea and spices, and vibrant cuisine and culture.", "geography_climate"),
    ("What are three must-visit places in Sri Lanka for first-timers?", "Three classic first-timer destinations in Sri Lanka are the ancient Sigiriya Rock Fortress in the Cultural Triangle, the historic walled city of Galle Dutch Fort on the southern coast, and the misty tea hills around Ella and Nuwara Eliya.", "unesco_landmarks"),
    ("Give me a quick Sri Lankan greeting in Sinhala and Tamil.", "In Sinhala, the traditional greeting is 'Ayubowan' (meaning 'may you live long'), and in Tamil, it is 'Vanakkam' (a respectful welcome). Both are often offered with palms pressed together.", "people_languages_society"),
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


def extract_clean_answer(raw_text: str, max_sentences: int = 4, max_words: int = 115) -> str:
    body = re.sub(r"^#[^\n]+\n+", "", raw_text.strip())
    body = re.sub(r"\s+", " ", body).strip()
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
    return " ".join(chosen).strip()


def clean_title(title: str) -> str:
    return re.sub(
        r"\s*\((?:Sri Lanka|province|district|river|king|bird|film|city|town)\)\s*$",
        "",
        title,
        flags=re.IGNORECASE,
    ).strip()


def main() -> int:
    rng = random.Random(2026)

    eval_rows = load_jsonl(EVAL_PATH)
    eval_prompts = {norm(r["question"]) for r in eval_rows if r.get("question")}
    print(f"Blocked {len(eval_prompts)} held-out eval prompts (0% leakage guard).")

    # Identify source passage IDs already used in Round 2 so we prioritize unseen articles!
    round2_rows = load_jsonl(ROUND2_PATH)
    seen_r2_source_ids: Set[str] = set()
    for r in round2_rows:
        rid = str(r.get("id", ""))
        if rid.startswith("wiki_r2__"):
            seen_r2_source_ids.add(rid[len("wiki_r2__"):])

    feedback_rows = load_jsonl(FEEDBACK_PATH)
    seed_rows = load_jsonl(SEED_PATH)
    core_cpt = load_jsonl(CORE_CPT_PATH)
    exp_cpt = load_jsonl(EXP_CPT_PATH)

    records: List[dict] = []
    blocked_prompts: Set[str] = set(eval_prompts)

    # 1. User feedback corrections (weight 2x)
    fb_kept = 0
    for row in feedback_rows:
        msgs = row.get("messages", [])
        first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        if not first_user or norm(first_user) in eval_prompts:
            continue
        blocked_prompts.add(norm(first_user))
        fb_kept += 1
        for rep in range(1, 3):
            r_copy = dict(row)
            r_copy["id"] = f"{row['id']}__r3w{rep}"
            records.append(r_copy)

    # 2. Natural conversational, identity & general sanity examples (15)
    conv_added = 0
    for idx, (u, a, pillar) in enumerate(CONVERSATIONAL_EXAMPLES, start=1):
        nu = norm(u)
        if nu in blocked_prompts:
            continue
        blocked_prompts.add(nu)
        conv_added += 1
        records.append(
            {
                "id": f"conv_r3__{idx:03d}",
                "pillar": pillar,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": u},
                    {"role": "assistant", "content": a},
                ],
            }
        )

    # 3. Curated seed conversations (weight 1x)
    seed_kept = 0
    for row in seed_rows:
        msgs = row.get("messages", [])
        first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        if not first_user or norm(first_user) in eval_prompts:
            continue
        if norm(first_user) in blocked_prompts:
            continue
        blocked_prompts.add(norm(first_user))
        seed_kept += 1
        r_copy = dict(row)
        r_copy["id"] = f"{row['id']}__r3"
        records.append(r_copy)

    # 4. Up to 450 grounded Overview Q&A pairs from sri_lanka_wiki_expanded.jsonl
    # Prioritize unseen articles first!
    exp_unseen = []
    exp_seen = []
    for row in exp_cpt:
        if row.get("section") != "Overview":
            continue
        title = str(row.get("title", "")).strip()
        if not title or title.lower().startswith("list of "):
            continue
        if row.get("id") in seen_r2_source_ids:
            exp_seen.append(row)
        else:
            exp_unseen.append(row)
    rng.shuffle(exp_unseen)
    rng.shuffle(exp_seen)

    exp_added = 0
    seen_exp_titles: Set[str] = set()
    for row in exp_unseen + exp_seen:
        if exp_added >= 450:
            break
        title = str(row.get("title", "")).strip()
        if title.lower() in seen_exp_titles:
            continue
        ans = extract_clean_answer(str(row.get("text", "")), max_sentences=4, max_words=115)
        if len(ans.split()) < 22:
            continue
        q = rng.choice(OVERVIEW_TEMPLATES).format(title=clean_title(title))
        nq = norm(q)
        if nq in blocked_prompts:
            continue
        seen_exp_titles.add(title.lower())
        blocked_prompts.add(nq)
        exp_added += 1
        records.append(
            {
                "id": f"exp_r3__{row['id']}",
                "pillar": row["pillar"],
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": ans},
                ],
            }
        )

    # 5. Up to 180 deeper section-level Q&A pairs from core sri_lanka_corpus.jsonl
    sec_candidates = []
    for row in core_cpt:
        sec = str(row.get("section", "")).strip()
        if not sec or sec.lower() == "overview":
            continue
        sec_l = sec.lower()
        if not any(kw in sec_l for kw in GOOD_SECTION_KEYWORDS):
            continue
        title = str(row.get("title", "")).strip()
        if not title or title.lower().startswith("list of "):
            continue
        sec_candidates.append(row)
    rng.shuffle(sec_candidates)

    sec_added = 0
    seen_title_sec: Set[str] = set()
    for row in sec_candidates:
        if sec_added >= 180:
            break
        title = str(row.get("title", "")).strip()
        sec = str(row.get("section", "")).strip()
        key = f"{title.lower()}::{sec.lower()}"
        if key in seen_title_sec:
            continue
        ans = extract_clean_answer(str(row.get("text", "")), max_sentences=4, max_words=115)
        if len(ans.split()) < 25:
            continue
        q = rng.choice(SECTION_TEMPLATES).format(title=clean_title(title), section=sec)
        nq = norm(q)
        if nq in blocked_prompts:
            continue
        seen_title_sec.add(key)
        blocked_prompts.add(nq)
        sec_added += 1
        records.append(
            {
                "id": f"sec_r3__{row['id']}",
                "pillar": row["pillar"],
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": ans},
                ],
            }
        )

    # Strict final leakage audit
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
        f"Built {len(records)} Round 3 SFT examples ({size_kb:.1f} KB) -> {OUT_PATH}\n"
        f"  - Feedback corrections   : {fb_kept} unique x 2 = {fb_kept * 2}\n"
        f"  - Conversational/identity: {conv_added}\n"
        f"  - Curated seed convos    : {seed_kept}\n"
        f"  - Expanded Wiki Overviews: {exp_added} (unseen pool: {len(exp_unseen)})\n"
        f"  - Core Wiki Deep Sections: {sec_added}\n"
        f"  - Eval leakage           : {leak_hits}"
    )
    print("\nBreakdown by pillar:")
    for p, cnt in sorted(pillar_counts.items()):
        print(f"  {p:<28} {cnt:>4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
