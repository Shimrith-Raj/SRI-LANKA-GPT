#!/usr/bin/env python3
"""
Build the Master SFT dataset (data/sft/sri_lanka_sft_master.jsonl) and stratified
validation split (data/sft/sri_lanka_sft_val.jsonl) for SRI-LANKA-GPT V2.

Sources:
  GOLD (priority='gold', upsampled 2x during Colab Stage 2 SFT):
    1. Cleaned data/sft/sri_lanka_feedback_sft.jsonl
    2. scripts/curated_knowledge_bank.py (CURATED_QA_BANK)
    3. data/sft/sri_lanka_seed_sft.jsonl (110 multi-pillar & multi-turn convos)
    4. scripts/build_round5_politics_sft.py (CORE/EXTRA politics, cuisine, conversational)
    5. data/sft/sri_lanka_politics_sft.jsonl (filtered >=10 words)
    6. data/cpt/sri_lanka_politics_cpt.jsonl (converted into detailed overview Q&As)

  GROUNDED WIKIPEDIA (priority='wiki', grammar-gated across all 664 articles):
    7. Overview + Section-specific Q&As from data/cpt/sri_lanka_corpus.jsonl
       and data/cpt/sri_lanka_wiki_expanded.jsonl, stratified across all 10 pillars.

Strict Two-Layer Zero-Leakage Guard against BOTH Eval v1 (50) and Eval v2 (150):
  - Layer 1: Exact normalized prompt match
  - Layer 2: Stopword-filtered content-token Jaccard similarity >= 0.65
"""

from __future__ import annotations

import difflib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from build_round5_politics_sft import (  # noqa: E402
    CONVERSATIONAL_EXAMPLES,
    CORE_POLITICS_QA,
    CUISINE_VARIANT_FIXES,
    EXTRA_POLITICS_QA,
)
from curated_knowledge_bank import CURATED_QA_BANK, SYSTEM_PROMPT  # noqa: E402
from v5_knowledge_expansion import V5_DEV_QA_80, V5_GOLD_QA  # noqa: E402

EVAL_V1_PATH = ROOT / "data" / "eval" / "sri_lanka_eval.jsonl"
EVAL_V2_PATH = ROOT / "data" / "eval" / "sri_lanka_eval_v2.jsonl"
OUT_DEV_QA_PATH = ROOT / "data" / "sft" / "sri_lanka_dev_qa.jsonl"
FEEDBACK_PATH = ROOT / "data" / "sft" / "sri_lanka_feedback_sft.jsonl"
SEED_PATH = ROOT / "data" / "sft" / "sri_lanka_seed_sft.jsonl"
POL_SFT_PATH = ROOT / "data" / "sft" / "sri_lanka_politics_sft.jsonl"
POL_CPT_PATH = ROOT / "data" / "cpt" / "sri_lanka_politics_cpt.jsonl"
CORE_CPT_PATH = ROOT / "data" / "cpt" / "sri_lanka_corpus.jsonl"
EXP_CPT_PATH = ROOT / "data" / "cpt" / "sri_lanka_wiki_expanded.jsonl"

OUT_MASTER_PATH = ROOT / "data" / "sft" / "sri_lanka_sft_master.jsonl"
OUT_VAL_PATH = ROOT / "data" / "sft" / "sri_lanka_sft_val.jsonl"

EXPECTED_PILLARS = [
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

BAD_LEAD_PATTERNS = (
    "this article",
    "may refer to",
    "following is a list",
    "list of ",
    "disambiguation",
    "coordinates:",
    "see also",
)

SUBJECTLESS_PREFIXES = (
    "also known as ",
    "officially known as ",
    "commonly known as ",
    "located in ",
    "situated in ",
    "is a ",
    "is an ",
    "is the ",
    "was a ",
    "was an ",
    "was the ",
)

GOOD_SECTIONS = {
    "history": [
        "Summarize the history of {title} in Sri Lanka.",
        "What is the historical background of {title}?",
    ],
    "geography": [
        "Describe the geography of {title} in Sri Lanka.",
        "What are the main geographical features of {title}?",
    ],
    "climate": [
        "What is the climate like in {title}?",
        "Describe the climate and weather patterns of {title}.",
    ],
    "architecture": [
        "What is notable about the architecture of {title}?",
        "Describe the architectural features of {title}.",
    ],
    "economy": [
        "Describe the economy of {title} in Sri Lanka.",
        "What are the key economic activities associated with {title}?",
    ],
    "culture": [
        "What is notable about the culture of {title}?",
        "Explain the cultural significance of {title} in Sri Lanka.",
    ],
    "wildlife": [
        "What wildlife can be found in {title}?",
        "Describe the wildlife and ecology of {title}.",
    ],
    "flora and fauna": [
        "Describe the flora and fauna of {title}.",
        "What plants and animals inhabit {title}?",
    ],
    "ecology": [
        "Explain the ecology and biodiversity of {title}.",
    ],
    "biodiversity": [
        "What makes the biodiversity of {title} significant?",
    ],
    "etymology": [
        "What is the etymology and origin of the name {title}?",
    ],
    "demographics": [
        "Describe the demographics of {title}.",
    ],
    "religion": [
        "What is the religious significance of {title} in Sri Lanka?",
    ],
    "education": [
        "Describe education in {title}.",
    ],
    "transport": [
        "How is transport organized in {title}?",
    ],
    "politics": [
        "Describe the political history or governance of {title}.",
    ],
    "festivals": [
        "What festivals are associated with {title}?",
    ],
    "tourism": [
        "Why do visitors travel to {title} in Sri Lanka?",
    ],
    "heritage": [
        "What is the heritage significance of {title}?",
    ],
    "cuisine": [
        "Describe the cuisine associated with {title}.",
    ],
    "conservation": [
        "What conservation efforts protect {title}?",
    ],
    "background": [
        "What is the historical background of {title}?",
    ],
    "origin": [
        "What are the origins of {title} in Sri Lanka?",
    ],
    "reign": [
        "Describe the reign of {title} in Sri Lankan history.",
    ],
    "early life": [
        "Tell me about the early life of {title}.",
    ],
    "career": [
        "Summarize the career and achievements of {title}.",
    ],
    "legacy": [
        "What is the historical legacy of {title} in Sri Lanka?",
    ],
    "design": [
        "Describe the design and construction of {title}.",
    ],
    "structure": [
        "Describe the structure and layout of {title}.",
    ],
    "features": [
        "What are the notable features of {title}?",
    ],
    "significance": [
        "Why is {title} significant in Sri Lanka?",
    ],
    "description": [
        "Provide a clear description of {title} in Sri Lanka.",
    ],
    "location": [
        "Where is {title} located and what surrounds it?",
    ],
    "habitat": [
        "What is the natural habitat and distribution of {title}?",
    ],
    "species": [
        "What notable species are associated with {title}?",
    ],
    "aftermath": [
        "What was the aftermath of {title} in Sri Lankan history?",
    ],
    "administration": [
        "How is {title} administered in Sri Lanka?",
    ],
    "tradition": [
        "Describe the traditions associated with {title}.",
    ],
    "literature": [
        "What is notable about the literature related to {title}?",
    ],
    "music": [
        "Describe the music traditions associated with {title}.",
    ],
    "art": [
        "What is notable about the art and craftsmanship of {title}?",
    ],
    "monument": [
        "What are the key monuments at {title}?",
    ],
    "temple": [
        "Tell me about the temple heritage of {title}.",
    ],
    "ingredient": [
        "What ingredients and preparation define {title}?",
    ],
    "preparation": [
        "How is {title} traditionally prepared in Sri Lanka?",
    ],
}

OVERVIEW_TEMPLATES = [
    "Tell me about {title} in Sri Lanka.",
    "What is {title}, and why is it notable in Sri Lanka?",
    "Give a clear overview of {title}.",
    "Can you explain what {title} is?",
]

BIO_OVERVIEW_TEMPLATES = [
    "Who was {title} in Sri Lankan history?",
    "Tell me about {title} and their role in Sri Lanka.",
    "Give a brief biography of {title}.",
]


def norm(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text)


def content_tokens(text: str) -> Set[str]:
    toks = norm(text).split()
    return {t for t in toks if len(t) >= 2 and t not in STOPWORDS}


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def is_leaked(
    prompt: str,
    eval_norms: Set[str],
    eval_token_sets: List[Set[str]],
    thresh: float = 0.65,
) -> bool:
    np = norm(prompt)
    if not np:
        return True
    if np in eval_norms:
        return True
    toks = content_tokens(prompt)
    if len(toks) >= 3:
        for et in eval_token_sets:
            if len(et) >= 3 and jaccard(toks, et) >= thresh:
                return True
    # V6: catch rephrasings that keep the eval wording ("why did X shrink" vs "did X reduce").
    for en in eval_norms:
        sm = difflib.SequenceMatcher(None, np, en)
        if sm.real_quick_ratio() >= 0.8 and sm.quick_ratio() >= 0.8 and sm.ratio() >= 0.8:
            return True
    return False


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


def clean_title(title: str) -> str:
    return re.sub(
        r"\s*\((?:Sri Lanka|province|district|river|king|bird|film|city|town|monarch|politician|cricketer|plant|animal)\)\s*$",
        "",
        title,
        flags=re.IGNORECASE,
    ).strip()


def clean_wiki_body(raw_text: str, title: str) -> str:
    body = re.sub(r"^#[^\n]+\n+", "", raw_text.strip())
    # Strip wiki artifacts
    body = re.sub(r"\(\s*see\s+List[^)]*\)", "", body, flags=re.IGNORECASE)
    body = re.sub(r"\(\s*listen\s*\)", "", body, flags=re.IGNORECASE)
    body = re.sub(r"\[citation needed\]", "", body, flags=re.IGNORECASE)
    body = re.sub(r"\[\d+\]", "", body)
    body = re.sub(r"\(\s*[;,:–-]*\s*\)", "", body)
    body = re.sub(r"\s+", " ", body).strip()

    low = body.lower()
    if any(bad in low[:220] for bad in BAD_LEAD_PATTERNS):
        return ""

    # Repair subjectless Wikipedia lead sentences
    for pref in SUBJECTLESS_PREFIXES:
        if low.startswith(pref):
            if pref.startswith(("is ", "was ")):
                body = f"{title} {body[0].lower()}{body[1:]}"
            else:
                body = f"{title}, {body[0].lower()}{body[1:]}"
            break

    # Split into clean sentences
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", body)
    chosen: List[str] = []
    total_w = 0
    for s in sents:
        s = s.strip()
        if not s or len(s.split()) < 6:
            continue
        if s.endswith(":"):
            break
        w = len(s.split())
        if chosen and total_w + w > 85:
            break
        chosen.append(s)
        total_w += w
        if len(chosen) >= 3 or total_w >= 80:
            break

    ans = " ".join(chosen).strip()
    wc = len(ans.split())
    if wc < 24 or wc > 95:
        return ""
    if not ans[0].isupper() or ans[-1] not in ".!?":
        return ""
    # Reject unbalanced parentheses or raw table-like strings
    if ans.count("(") != ans.count(")"):
        return ""
    if ans.count("|") >= 2 or ans.count("==") >= 1:
        return ""
    return ans


def is_biographical(text: str) -> bool:
    head = text[:260].lower()
    return any(
        k in head
        for k in (
            "was a sri lankan",
            "is a sri lankan",
            "was a ceylonese",
            "was king of",
            "was the king of",
            "was a monarch",
            "reigned from",
            "(born ",
            "was a sinhalese",
            "was a tamil",
        )
    )


def ensure_system_prompt(msgs: List[dict]) -> List[dict]:
    if not msgs or msgs[0].get("role") != "system":
        return [{"role": "system", "content": SYSTEM_PROMPT}] + list(msgs)
    out = list(msgs)
    out[0] = {"role": "system", "content": SYSTEM_PROMPT}
    return out


def main() -> int:
    rng = random.Random(202607)

    eval_v1 = load_jsonl(EVAL_V1_PATH)
    eval_v2 = load_jsonl(EVAL_V2_PATH)
    OUT_DEV_QA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_DEV_QA_PATH.open("w", encoding="utf-8") as f:
        for item in V5_DEV_QA_80:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    eval_questions = [r["question"] for r in eval_v1 + eval_v2 + V5_DEV_QA_80 if r.get("question")]
    eval_norms = {norm(q) for q in eval_questions}
    eval_token_sets = [content_tokens(q) for q in eval_questions]
    print(f"Loaded {len(eval_questions)} held-out guard prompts (v1={len(eval_v1)}, v2={len(eval_v2)}, dev_v5={len(V5_DEV_QA_80)}).")

    seen_prompts: Set[str] = set()
    gold_records: List[dict] = []
    wiki_records: List[dict] = []
    leaked_blocked = 0
    short_skipped = 0

    def try_add(
        rec_id: str,
        pillar: str,
        messages: List[dict],
        priority: str,
        bucket: List[dict],
        upsample: int = 1,
    ) -> bool:
        nonlocal leaked_blocked, short_skipped
        msgs = ensure_system_prompt(messages)
        first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "").strip()
        assts = [m.get("content", "").strip() for m in msgs if m.get("role") == "assistant"]
        if not first_user or not assts or any(len(a.split()) < 10 for a in assts):
            short_skipped += 1
            return False
        nu = norm(first_user)
        if nu in seen_prompts:
            return False
        if is_leaked(first_user, eval_norms, eval_token_sets):
            leaked_blocked += 1
            return False
        seen_prompts.add(nu)
        bucket.append(
            {
                "id": rec_id,
                "pillar": pillar if pillar in EXPECTED_PILLARS else "economy_governance_symbols",
                "priority": priority,
                "upsample": upsample,
                "messages": msgs,
            }
        )
        return True

    # 1. Cleaned feedback SFT
    c_fb = sum(
        1
        for i, r in enumerate(load_jsonl(FEEDBACK_PATH), start=1)
        if try_add(f"gold_fb__{i:03d}", r.get("pillar", "economy_governance_symbols"), r.get("messages", []), "gold", gold_records, upsample=2)
    )

    # 2. Curated Knowledge Bank
    c_bank = sum(
        1
        for i, (u, a, p) in enumerate(CURATED_QA_BANK, start=1)
        if try_add(f"gold_bank__{i:03d}", p, [{"role": "user", "content": u}, {"role": "assistant", "content": a}], "gold", gold_records, upsample=2)
    )

    # 2b. V5 High-Density Contrastive & Presupposition Gold Q&As
    c_v5 = sum(
        1
        for i, (u, a, p) in enumerate(V5_GOLD_QA, start=1)
        if try_add(f"gold_v5__{i:03d}", p, [{"role": "user", "content": u}, {"role": "assistant", "content": a}], "gold", gold_records, upsample=2)
    )

    # 3. Curated Seed SFT (110 multi-pillar & multi-turn conversations)
    c_seed = sum(
        1
        for i, r in enumerate(load_jsonl(SEED_PATH), start=1)
        if try_add(f"gold_seed__{i:03d}", r.get("pillar", "ancient_medieval_history"), r.get("messages", []), "gold", gold_records, upsample=2)
    )

    # 4. Round 5 Politics + Cuisine + Conversational
    r5_all = (
        list(CORE_POLITICS_QA)
        + list(EXTRA_POLITICS_QA)
        + list(CUISINE_VARIANT_FIXES)
        + list(CONVERSATIONAL_EXAMPLES)
    )
    c_r5 = sum(
        1
        for i, (u, a, p) in enumerate(r5_all, start=1)
        if try_add(f"gold_r5__{i:03d}", p, [{"role": "user", "content": u}, {"role": "assistant", "content": a}], "gold", gold_records, upsample=2)
    )

    # 5. Politics SFT (bulk single-pillar — upsample=1 to preserve pillar balance)
    c_pol_sft = sum(
        1
        for i, r in enumerate(load_jsonl(POL_SFT_PATH), start=1)
        if try_add(f"gold_polsft__{i:03d}", "economy_governance_symbols", r.get("messages", []), "gold", gold_records, upsample=1)
    )

    # 6. Politics & Reference CPT -> detailed overview Q&As (upsample=1 for pillar balance)
    c_pol_cpt = 0
    for i, r in enumerate(load_jsonl(POL_CPT_PATH), start=1):
        title = str(r.get("title", "")).strip()
        body = re.sub(r"^#[^\n]+\n+", "", str(r.get("text", "")).strip()).strip()
        if not title or len(body.split()) < 30:
            continue
        q = f"Give a detailed overview of {title} in Sri Lanka."
        if try_add(f"gold_polcpt__{i:03d}", r.get("pillar", "economy_governance_symbols"), [{"role": "user", "content": q}, {"role": "assistant", "content": body}], "gold", gold_records, upsample=1):
            c_pol_cpt += 1

    print(
        f"Gold SFT kept: {len(gold_records)} "
        f"(fb={c_fb}, bank={c_bank}, v5={c_v5}, seed={c_seed}, r5={c_r5}, pol_sft={c_pol_sft}, pol_cpt={c_pol_cpt})"
    )

    # 7. Grammar-Gated Wikipedia Q&A extraction (Core + Expanded)
    core_cpt = load_jsonl(CORE_CPT_PATH)
    exp_cpt = load_jsonl(EXP_CPT_PATH)

    overview_candidates: List[dict] = []
    section_candidates: List[dict] = []
    for row in core_cpt + exp_cpt:
        title = str(row.get("title", "")).strip()
        sec = str(row.get("section", "")).strip()
        if not title or title.lower().startswith("list of "):
            continue
        if sec.lower() == "overview":
            overview_candidates.append(row)
        else:
            sec_l = sec.lower()
            matched_key = next((k for k in GOOD_SECTIONS if k in sec_l), None)
            if matched_key:
                r2 = dict(row)
                r2["_sec_key"] = matched_key
                section_candidates.append(r2)

    rng.shuffle(overview_candidates)
    rng.shuffle(section_candidates)

    # Extract Overview Q&As first (unique by title)
    seen_wiki_titles: Set[str] = set()
    wiki_by_pillar: Dict[str, List[dict]] = defaultdict(list)

    for row in overview_candidates:
        title = str(row["title"]).strip()
        t_low = title.lower()
        if t_low in seen_wiki_titles:
            continue
        ct = clean_title(title)
        ans = clean_wiki_body(str(row.get("text", "")), ct)
        if not ans:
            continue
        tmpl = rng.choice(BIO_OVERVIEW_TEMPLATES if is_biographical(ans) else OVERVIEW_TEMPLATES)
        q = tmpl.format(title=ct)
        rec_id = f"wiki_ov__{row['id']}"
        pillar = row["pillar"]
        if try_add(rec_id, pillar, [{"role": "user", "content": q}, {"role": "assistant", "content": ans}], "wiki", wiki_by_pillar[pillar]):
            seen_wiki_titles.add(t_low)

    # Extract Section-specific Q&As to deepen coverage & balance pillars
    seen_title_sec: Set[str] = set()
    target_per_pillar = 90
    for row in section_candidates:
        pillar = row["pillar"]
        if len(wiki_by_pillar[pillar]) >= target_per_pillar:
            continue
        title = str(row["title"]).strip()
        sec_key = row["_sec_key"]
        key = f"{title.lower()}::{sec_key}"
        if key in seen_title_sec:
            continue
        ct = clean_title(title)
        ans = clean_wiki_body(str(row.get("text", "")), ct)
        if not ans:
            continue
        q = rng.choice(GOOD_SECTIONS[sec_key]).format(title=ct)
        rec_id = f"wiki_sec__{row['id']}"
        if try_add(rec_id, pillar, [{"role": "user", "content": q}, {"role": "assistant", "content": ans}], "wiki", wiki_by_pillar[pillar]):
            seen_title_sec.add(key)

    for p in EXPECTED_PILLARS:
        wiki_records.extend(wiki_by_pillar[p][:target_per_pillar])

    print(
        f"Wiki SFT kept: {len(wiki_records)} | eval leaks blocked={leaked_blocked} | "
        f"short/malformed skipped={short_skipped}"
    )

    all_records = gold_records + wiki_records
    rng.shuffle(all_records)

    # Stratified validation split: 15 per pillar (150 total, mixing gold & wiki)
    by_pillar: Dict[str, List[dict]] = defaultdict(list)
    for r in all_records:
        by_pillar[r["pillar"]].append(r)

    val_records: List[dict] = []
    train_records: List[dict] = []
    for p in EXPECTED_PILLARS:
        items = by_pillar[p]
        gold_p = [x for x in items if x["priority"] == "gold"]
        wiki_p = [x for x in items if x["priority"] == "wiki"]
        rng.shuffle(gold_p)
        rng.shuffle(wiki_p)
        n_val_gold = min(10, max(5, len(gold_p) // 8))
        n_val_wiki = 15 - n_val_gold
        val_p = gold_p[:n_val_gold] + wiki_p[:n_val_wiki]
        train_p = gold_p[n_val_gold:] + wiki_p[n_val_wiki:]
        val_records.extend(val_p)
        train_records.extend(train_p)

    rng.shuffle(train_records)
    rng.shuffle(val_records)

    OUT_MASTER_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_MASTER_PATH.open("w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with OUT_VAL_PATH.open("w", encoding="utf-8") as f:
        for r in val_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"\nWrote Master SFT: {len(train_records)} rows ({OUT_MASTER_PATH.stat().st_size / 1024:.1f} KB) -> {OUT_MASTER_PATH}"
    )
    print(
        f"Wrote Val SFT   : {len(val_records)} rows ({OUT_VAL_PATH.stat().st_size / 1024:.1f} KB) -> {OUT_VAL_PATH}"
    )
    print("\nMaster SFT breakdown by pillar:")
    pc = Counter(r["pillar"] for r in train_records)
    for p in EXPECTED_PILLARS:
        gc = sum(1 for r in train_records if r["pillar"] == p and r["priority"] == "gold")
        wc = sum(1 for r in train_records if r["pillar"] == p and r["priority"] == "wiki")
        print(f"  {p:<28} total={pc[p]:>4}  (gold={gc:>3}, wiki={wc:>3})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
