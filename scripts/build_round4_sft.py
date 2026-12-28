#!/usr/bin/env python3
"""
Build the Round 4 precision polish dataset (data/sft/sri_lanka_sft_round4.jsonl):
100% verified, zero-noise examples (NO auto-extracted Wikipedia snippets!):
  - User UI feedback corrections (data/sft/sri_lanka_feedback_sft.jsonl, 4x weight)
  - 15 conversational, identity & general sanity examples (4x weight)
  - 8 targeted precision Q&A fixes (dishes separation, Wilpattu villus, Sri Lanka size/rank, etc., 3x weight)
  - 110 curated 10-pillar seed conversations (data/sft/sri_lanka_seed_sft.jsonl, 2x weight)

Strictly blocks all 50 held-out eval prompts (0% leakage).
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import List, Set, Tuple

SYSTEM_PROMPT = (
    "You are SRI-LANKA-GPT, a knowledgeable, accurate, and friendly expert on "
    "Sri Lanka — covering its history, geography, cuisine, culture, festivals, "
    "religions, UNESCO landmarks, wildlife, languages, society, economy, and "
    "governance. Answer clearly and directly from your knowledge without tool "
    "calling. When asked non-Sri-Lanka questions, answer helpfully and normally."
)

FEEDBACK_PATH = Path("data/sft/sri_lanka_feedback_sft.jsonl")
SEED_PATH = Path("data/sft/sri_lanka_seed_sft.jsonl")
EVAL_PATH = Path("data/eval/sri_lanka_eval.jsonl")
OUT_PATH = Path("data/sft/sri_lanka_sft_round4.jsonl")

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

TARGETED_FIXES: List[Tuple[str, str, str]] = [
    (
        "Tell me about Wilpattu National Park.",
        "Wilpattu National Park, located in northwestern Sri Lanka across the Puttalam and Anuradhapura districts, is Sri Lanka's largest and oldest national park. It is named after its distinctive natural sand-rimmed rainwater lakes called 'villus' (from 'willu-pattu', meaning Land of Lakes), which dot dense forest habitat. It is prized for spotting elusive Sri Lankan leopards, sloth bears, Asian elephants, barking deer, and rich wetland birdlife.",
        "wildlife_biodiversity",
    ),
    (
        "How big is Sri Lanka?",
        "Sri Lanka has a total land and inland water area of about 65,610 square kilometers (25,332 square miles), making it roughly the 120th largest country in the world by area—similar in size to Ireland or the U.S. state of West Virginia. It stretches about 432 km from north to south and 224 km from east to west.",
        "geography_climate",
    ),
    (
        "What is the difference between hoppers, kiribath, and kottu roti?",
        "These are three completely distinct Sri Lankan dishes: Hoppers (appa) are crisp, bowl-shaped fermented rice-flour and coconut-milk pancakes cooked in rounded pans, often topped with an egg. Kiribath is creamy coconut-milk rice cut into diamond-shaped wedges, served for New Year and auspicious mornings. Kottu roti is a savory evening street food made by chopping flat godamba roti on a hot iron griddle with eggs, vegetables, curry gravy, and optional meat or cheese.",
        "cuisine_food",
    ),
    (
        "What were the ancient names of Sri Lanka?",
        "Historically, Sri Lanka was known by several famous names across different eras and cultures: Ceylon (during European colonial rule and until 1972), Serendib (used by Arab traders, giving rise to the English word 'serendipity'), Taprobane (used by ancient Greeks and Romans), Tambapanni (from the arrival of Prince Vijaya), and Lanka / Heladiva in local chronicles.",
        "ancient_medieval_history",
    ),
    (
        "What are Sri Lanka's main national parks?",
        "Sri Lanka's best-known national parks include Yala (famous for high Sri Lankan leopard density), Wilpattu (the largest and oldest, named for its natural 'villus' lakes), Udawalawe (reliable year-round elephant sightings), Minneriya and Kaudulla (famous for the seasonal elephant 'Gathering'), Horton Plains (highland plateau with World's End cliff), Bundala (Ramsar migratory bird wetland), and Kumana (eastern bird sanctuary).",
        "wildlife_biodiversity",
    ),
    (
        "When did Sri Lanka become a republic and change its name from Ceylon?",
        "Ceylon gained independence from Britain on February 4, 1948, as a Dominion within the Commonwealth. It became a sovereign republic and officially adopted the name 'Sri Lanka' on May 22, 1972, under the 1972 Constitution during Prime Minister Sirimavo Bandaranaike's second term.",
        "colonial_modern_history",
    ),
    (
        "Who built Sigiriya Rock Fortress?",
        "Sigiriya Rock Fortress ('Lion Rock') was built by King Kashyapa I (reigned 477–495 CE) in the 5th century CE as his royal palace and citadel in Sri Lanka's Matale District. It is famous for its symmetrical water gardens, 5th-century frescoes, the polished Mirror Wall, and giant sculpted lion paws framing the summit staircase.",
        "unesco_landmarks",
    ),
    (
        "What is Sri Lanka's official name and population?",
        "Sri Lanka's official name is the Democratic Socialist Republic of Sri Lanka, and it has a population of roughly 22 million people. Its official languages are Sinhala and Tamil, with English designated constitutionally as the link language.",
        "economy_governance_symbols",
    ),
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


def main() -> int:
    rng = random.Random(101)

    eval_rows = load_jsonl(EVAL_PATH)
    eval_prompts = {norm(r["question"]) for r in eval_rows if r.get("question")}
    print(f"Blocked {len(eval_prompts)} held-out eval prompts (0% leakage guard).")

    feedback_rows = load_jsonl(FEEDBACK_PATH)
    seed_rows = load_jsonl(SEED_PATH)

    records: List[dict] = []
    seen_prompts: Set[str] = set(eval_prompts)

    # 1. User feedback corrections (weight 4x)
    fb_kept = 0
    for row in feedback_rows:
        msgs = row.get("messages", [])
        first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        if not first_user or norm(first_user) in eval_prompts:
            continue
        seen_prompts.add(norm(first_user))
        fb_kept += 1
        for rep in range(1, 5):
            r_copy = dict(row)
            r_copy["id"] = f"{row['id']}__r4w{rep}"
            records.append(r_copy)

    # 2. Conversational / identity / general sanity examples (weight 4x)
    conv_kept = 0
    for idx, (u, a, pillar) in enumerate(CONVERSATIONAL_EXAMPLES, start=1):
        nu = norm(u)
        if nu in seen_prompts:
            continue
        seen_prompts.add(nu)
        conv_kept += 1
        for rep in range(1, 5):
            records.append(
                {
                    "id": f"conv_r4__{idx:03d}__w{rep}",
                    "pillar": pillar,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": u},
                        {"role": "assistant", "content": a},
                    ],
                }
            )

    # 3. Targeted precision fixes (weight 3x)
    fix_kept = 0
    for idx, (u, a, pillar) in enumerate(TARGETED_FIXES, start=1):
        nu = norm(u)
        if nu in seen_prompts:
            continue
        seen_prompts.add(nu)
        fix_kept += 1
        for rep in range(1, 4):
            records.append(
                {
                    "id": f"fix_r4__{idx:03d}__w{rep}",
                    "pillar": pillar,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": u},
                        {"role": "assistant", "content": a},
                    ],
                }
            )

    # 4. Curated seed conversations (weight 2x)
    seed_kept = 0
    for row in seed_rows:
        msgs = row.get("messages", [])
        first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        if not first_user or norm(first_user) in eval_prompts:
            continue
        if norm(first_user) in seen_prompts:
            continue
        seen_prompts.add(norm(first_user))
        seed_kept += 1
        for rep in range(1, 3):
            r_copy = dict(row)
            r_copy["id"] = f"{row['id']}__r4w{rep}"
            records.append(r_copy)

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
        f"Built {len(records)} Round 4 precision SFT examples ({size_kb:.1f} KB) -> {OUT_PATH}\n"
        f"  - Feedback corrections   : {fb_kept} unique x 4 = {fb_kept * 4}\n"
        f"  - Conversational/identity: {conv_kept} unique x 4 = {conv_kept * 4}\n"
        f"  - Targeted precision fix : {fix_kept} unique x 3 = {fix_kept * 3}\n"
        f"  - Curated seed convos    : {seed_kept} unique x 2 = {seed_kept * 2}\n"
        f"  - Eval leakage           : {leak_hits}"
    )
    print("\nBreakdown by pillar:")
    for p, cnt in sorted(pillar_counts.items()):
        print(f"  {p:<28} {cnt:>4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
