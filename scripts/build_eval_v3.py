#!/usr/bin/env python3
"""
Build Eval v3: a fresh, never-tuned 200-question closed-book test for SRI-LANKA-GPT.

Output: data/eval/sri_lanka_eval_v3.jsonl

  * Same schema as data/eval/sri_lanka_eval_v2.jsonl plus one field, `source_ref`,
    naming the knowledge-source file and entry each fact was taken from.
  * 10 pillars x 17 core_factual (170) + 30 false_premise (3 per pillar) = 200.
  * Every fact comes from the project's own knowledge sources
    (scripts/curated_knowledge_bank.py, scripts/v5_knowledge_expansion.py,
    data/cpt/*.jsonl), so v3 measures recall of taught facts, and each aims at a
    fact the v1/v2 evals and the v5 dev probe do not already test.
  * Leak guard (both directions, thresholds from the v3 brief): every question is
    compared with eval v1, eval v2, the dev probe, every data/sft/*.jsonl prompt,
    question-like lines of every data/cpt/*.jsonl doc, and the questions in the two
    Python knowledge banks. A question is a leak if its normalised text matches
    exactly, or token Jaccard > 0.8, or Jaccard > 0.45 with difflib ratio > 0.8.
    The script exits non-zero on any hit, any schema error or a wrong count.

RULE: never train on this file and score it once per model version.

Usage:
    python scripts/build_eval_v3.py
"""

from __future__ import annotations

import difflib
import glob
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

OUT_PATH = ROOT / "data" / "eval" / "sri_lanka_eval_v3.jsonl"
EVAL_V1_PATH = ROOT / "data" / "eval" / "sri_lanka_eval.jsonl"
EVAL_V2_PATH = ROOT / "data" / "eval" / "sri_lanka_eval_v2.jsonl"
DEV_QA_PATH = ROOT / "data" / "sft" / "sri_lanka_dev_qa.jsonl"

PILLARS = [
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
CORE_PER_PILLAR = 17
FP_PER_PILLAR = 3

# Source files (source_ref = "<file>::<entry>")
CKB = "scripts/curated_knowledge_bank.py"
V5 = "scripts/v5_knowledge_expansion.py"
POL = "data/cpt/sri_lanka_politics_cpt.jsonl"
CORP = "data/cpt/sri_lanka_corpus.jsonl"
WIKI = "data/cpt/sri_lanka_wiki_expanded.jsonl"
MAUG = "data/cpt/sri_lanka_v3_multiaug_cpt.jsonl"

ITEMS: List[dict] = []


def _add(category: str, pillar: str, question: str, required: List[List[str]], reference: str,
         source_ref: str, forbidden: Optional[List[str]] = None, kw: Optional[List[str]] = None) -> None:
    # "Which of these is NOT ..." answers naturally put "not" right before the answer,
    # so the local-negation check is off for them (forbidden claims guard them instead).
    is_not_question = " NOT " in question
    keywords = [g[0] for g in required]
    for k in kw or []:
        if k not in keywords:
            keywords.append(k)
    ITEMS.append({
        "pillar": pillar,
        "category": category,
        "question": question,
        "expected_keywords": keywords,
        "required_concepts": required,
        "forbidden_concepts": [f.lower() for f in (forbidden or [])],
        "check_negation": category == "core_factual" and not is_not_question,
        "reference_answer": reference,
        "source_ref": source_ref,
    })


def C(pillar, question, required, reference, source_ref, forbidden=None, kw=None):
    _add("core_factual", pillar, question, required, reference, source_ref, forbidden, kw)


def F(pillar, question, required, forbidden, reference, source_ref, kw=None):
    _add("false_premise", pillar, question, required, reference, source_ref, forbidden, kw)


# ===========================================================================
# 1. ANCIENT & MEDIEVAL HISTORY
# ===========================================================================
P = "ancient_medieval_history"
C(P, "According to the chronicles, how many major reservoirs is King Vasabha of the Lambakanna dynasty credited with building?",
  [["11", "eleven"]],
  "King Vasabha (reigned 67-111 CE), founder of the Lambakanna dynasty, is credited with building 11 major reservoirs and 12 canals.",
  f"{CKB}::HANDCRAFTED_QA[0] (King Vasabha)", forbidden=["16 reservoirs", "16 major reservoirs", "16 tanks"], kw=["Vasabha"])
C(P, "Which king founded the Kingdom of Dambadeniya after Kalinga Magha's sack of Polonnaruwa?",
  [["Vijayabahu III", "Vijayabahu the Third", "Vijayabahu 3"]],
  "King Vijayabahu III established the Kingdom of Dambadeniya in the 13th century, after Kalinga Magha's 1215 invasion of Polonnaruwa.",
  f"{CKB}::HANDCRAFTED_QA[3] (Kingdom of Dambadeniya)", kw=["Dambadeniya"])
C(P, "Vijayabahu III's son and successor at Dambadeniya drove back Magha's forces and presided over a golden age of Sinhala literature. Who was he?",
  [["Parakramabahu II", "Parakramabahu the Second", "Parakramabahu 2"]],
  "King Parakramabahu II, son of Vijayabahu III, drove back Magha's forces, safeguarded the Tooth Relic and fostered a golden age of Sinhala literature at Dambadeniya.",
  f"{CKB}::HANDCRAFTED_QA[3] (Kingdom of Dambadeniya)", kw=["Dambadeniya"])
C(P, "In what year did Kalinga Magha invade and devastate Polonnaruwa?",
  [["1215"]],
  "Kalinga Magha invaded and devastated Polonnaruwa in 1215 CE, after which Sinhalese capitals shifted south-west to Dambadeniya and beyond.",
  f"{POL}::ref_cpt__003 (Chronology of Ancient and Medieval Kingdoms)", kw=["Kalinga Magha"])
C(P, "Which king made the granite outcrop of Yapahuwa his fortified capital in the late 13th century?",
  [["Bhuvanaikabahu I", "Bhuvanekabahu I", "Buvanekabahu I", "Bhuvanaikabahu the First", "Bhuvanekabahu the First"]],
  "King Bhuvanaikabahu I made Yapahuwa the royal capital (c. 1273-1284), fortifying the rock and building its ornate stone staircase to the Tooth Relic shrine.",
  f"{CKB}::HANDCRAFTED_QA[4] (Yapahuwa)", kw=["Yapahuwa"])
C(P, "Which 12th-century Polonnaruwa king, famed for leaving more stone inscriptions than any other Sri Lankan monarch, built the Rankoth Vehera stupa?",
  [["Nissanka Malla", "Nissankamalla", "Nishshanka Malla", "Nishshankamalla"]],
  "King Nissanka Malla (reigned 1187-1196 CE) left more stone inscriptions than any other Sri Lankan monarch and built the Rankoth Vehera stupa in Polonnaruwa.",
  f"{CKB}::HANDCRAFTED_QA[7] (King Nissanka Malla)", forbidden=["parakramabahu i built rankoth vehera", "rankoth vehera was built by parakramabahu"], kw=["Rankoth Vehera"])
C(P, "The 1521 Vijayaba Kollaya split the Kingdom of Kotte into three realms. Which of these was NOT one of them: Kotte, Sitawaka, Raigama or Kandy?",
  [["Kandy", "Kandyan"]],
  "The 1521 Vijayaba Kollaya split Kotte into Kotte, Sitawaka and Raigama; Kandy was not one of the three, being a separate inland kingdom.",
  f"{V5}::V5_ENTITY_CARDS[63] (Vijayaba Kollaya of 1521)", forbidden=["raigama was not one", "sitawaka was not one"], kw=["Raigama"])
C(P, "What is the Sinhala name for the stone riprap facing laid on the inner slope of ancient reservoir embankments to break the force of waves?",
  [["ralapanawa", "rala panawa", "ralapanawe"]],
  "The ralapanawa was the stone riprap lining on the inner face of ancient earthen tank embankments that absorbed wave impact and prevented erosion.",
  f"{CKB}::HANDCRAFTED_QA[5] (ralapanawa, sorowwa, bisokotuwa)", kw=["riprap"])
C(P, "What is the Sinhala term for the ancient village cascade tank systems that recycled drainage water down a chain of small reservoirs?",
  [["ellanga", "ellangawa", "elangawa", "elanga"]],
  "Village cascade tank systems are called ellanga; they recycled drainage water sequentially down micro-watersheds through chains of small tanks.",
  f"{POL}::ref_cpt__005 (Ancient Sri Lankan Hydraulic Engineering)", kw=["cascade"])
C(P, "Which Polonnaruwa king declared that not even a drop of rain should reach the sea without first being made useful to people?",
  [["Parakramabahu I", "Parakramabahu the Great", "Parakramabahu the First", "Maha Parakramabahu", "Parakramabahu"]],
  "King Parakramabahu I (1153-1186 CE) of Polonnaruwa is credited with the maxim that not a single drop of rain should flow to the sea without first serving humanity.",
  f"{POL}::ref_cpt__005 (Ancient Sri Lankan Hydraulic Engineering)", kw=["Polonnaruwa"])
C(P, "The Yoda Ela canal falls extremely gently along its 87-kilometre course. Roughly how many centimetres does it drop per kilometre?",
  [["10 to 20", "10-20", "10 20", "10 and 20", "10 cm", "20 cm", "ten to twenty", "10 centimetres", "20 centimetres", "10 centimeters", "20 centimeters"]],
  "The Yoda Ela (Jaya Ganga) falls only about 10 to 20 centimetres per kilometre over its 87 km course from Kala Wewa to Tissa Wewa.",
  f"{CKB}::HANDCRAFTED_QA[6] (Yoda Ela canal)", kw=["Yoda Ela"])
C(P, "Which legendary prince is traditionally said to have founded the Kingdom of Tambapanni around 543 BCE?",
  [["Vijaya", "Prince Vijaya"]],
  "Tradition holds that Prince Vijaya founded the Kingdom of Tambapanni around 543 BCE, beginning Sri Lanka's recorded monarchical history.",
  f"{POL}::ref_cpt__003 (Chronology of Ancient and Medieval Kingdoms)", forbidden=["vijayabahu"], kw=["Tambapanni"])
C(P, "Which South Indian king, remembered for his just rule, held Anuradhapura until Dutugamunu defeated him in the 2nd century BCE?",
  [["Elara", "Ellalan", "Elalan", "Ellala"]],
  "King Elara (205-161 BCE) ruled Anuradhapura with a reputation for justice until King Dutugamunu defeated him and unified the island.",
  f"{POL}::ref_cpt__004 (Major Ancient and Medieval Monarchs)", kw=["Dutugamunu"])
C(P, "Who was the father of King Kashyapa I, the builder of Sigiriya?",
  [["Dhatusena"]],
  "King Kashyapa I (477-495 CE), builder of Sigiriya, was the son of King Dhatusena (459-477 CE), the builder of Kala Wewa.",
  f"{V5}::V5_ENTITY_CARDS[77] (King Dhatusena) + {POL}::ref_cpt__004", kw=["Kashyapa"])
C(P, "Which dynasty ruled the northern Jaffna Kingdom from its capital at Nallur?",
  [["Aryacakravarti", "Aryachakravarti", "Arya Chakravarti", "Aryachakravarthi", "Ariyachakravarti", "Arya Chakravarthi"]],
  "The Aryacakravarti dynasty ruled the northern Jaffna Kingdom, centred at Nallur, from about 1215 until the Portuguese conquest in 1619.",
  f"{POL}::ref_cpt__003 (Chronology of Ancient and Medieval Kingdoms)", kw=["Jaffna"])
C(P, "What is the name of the 4th-century CE Pali verse chronicle, known as the 'Island Chronicle', that predates the Mahavamsa?",
  [["Dipavamsa", "Deepavamsa", "Dipavansa", "Deepavansa"]],
  "The Dipavamsa ('Island Chronicle'), composed in Pali verse in the 4th century CE, is the oldest surviving Sri Lankan chronicle and predates the Mahavamsa.",
  f"{MAUG}::v3_maug_028 (Dipavamsa, Island Chronicle)", kw=["Pali"])
C(P, "The Mahavamsa's main narrative closes with the reign of which 4th-century Anuradhapura king?",
  [["Mahasena", "Mahasen"]],
  "The Mahavamsa traces royal and Buddhist history up to King Mahasena in the 4th century CE; the Culavamsa continues from there.",
  f"{V5}::V5_GOLD_QA[189] (Mahavamsa vs Culavamsa)", kw=["Mahavamsa"])

F(P, "Why did King Vasabha build the 122-metre Jetavanaramaya stupa?",
  [["Mahasena", "Mahasen"], ["not Vasabha", "did not build", "didn't build", "was built by Mahasena", "actually", "rather", "reservoirs"]],
  ["vasabha built the jetavanaramaya because", "yes, vasabha built"],
  "King Vasabha did not build Jetavanaramaya. The 122-metre brick stupa was built by King Mahasena (274-301 CE); Vasabha (67-111 CE) is remembered for reservoirs and canals.",
  f"{CKB}::HANDCRAFTED_QA[1] (King Mahasena) + HANDCRAFTED_QA[0] (King Vasabha)")
F(P, "Why did the Anuradhapura Kingdom fall to the Portuguese in 1017 CE?",
  [["Chola", "Cholas"], ["not the Portuguese", "not Portuguese", "1505", "did not arrive", "Rajaraja", "Rajendra", "centuries later"]],
  ["fell to the portuguese because", "yes, the portuguese conquered anuradhapura"],
  "It did not fall to the Portuguese, who only reached Sri Lanka in 1505. The Anuradhapura Kingdom ended in 1017 CE when the South Indian Chola Empire under Rajaraja I and Rajendra I conquered it.",
  f"{CKB}::HANDCRAFTED_QA[9] (End of the Anuradhapura Kingdom)")
F(P, "How badly were King Vimaladharmasuriya I's forces beaten by the Portuguese at the Battle of Danture in 1594?",
  [["won", "victory", "victorious", "defeated the Portuguese", "Portuguese were defeated", "routed", "triumphed"],
   ["not beaten", "were not beaten", "was not defeated", "did not lose", "actually", "Kandyan victory", "opposite"]],
  ["portuguese won the battle of danture", "yes, vimaladharmasuriya was badly beaten"],
  "They were not beaten. King Vimaladharmasuriya I of Kandy defeated the Portuguese expedition at the Battle of Danture in 1594, securing Kandy's independence.",
  f"{CKB}::HANDCRAFTED_QA[8] (King Vimaladharmasuriya I)")

# ===========================================================================
# 2. COLONIAL & MODERN HISTORY
# ===========================================================================
P = "colonial_modern_history"
C(P, "The 1953 Hartal broke out after the government withdrew its subsidy on which staple food?",
  [["rice"]],
  "The August 1953 Hartal erupted after Dudley Senanayake's government removed the rice subsidy, causing rice prices to triple.",
  f"{CKB}::HANDCRAFTED_QA[13] (1953 Hartal)", kw=["subsidy"])
C(P, "Under which 1802 treaty did maritime Ceylon formally become a British Crown Colony?",
  [["Treaty of Amiens", "Amiens"]],
  "Britain seized the Dutch coastal possessions in 1796, and maritime Ceylon became a British Crown Colony in 1802 under the Treaty of Amiens.",
  f"{CKB}::HANDCRAFTED_QA[15] (British replace the Dutch)", kw=["1802"])
C(P, "What fungal disease wiped out British Ceylon's coffee plantations in the 1870s and 1880s, pushing planters toward tea?",
  [["coffee rust", "Hemileia vastatrix", "Hemileia", "leaf rust", "coffee leaf rust", "rust"]],
  "Coffee rust (Hemileia vastatrix), a fungal leaf disease, devastated Ceylon's coffee plantations in the 1870s-1880s, and planters switched to tea.",
  f"{CKB}::HANDCRAFTED_QA[16] (Coffee blight)", kw=["coffee"])
C(P, "How many Sri Lankan soldiers died in the LTTE ambush in Jaffna on 23 July 1983 that set off Black July?",
  [["13", "thirteen"]],
  "An LTTE ambush in Jaffna on 23 July 1983 killed 13 Sri Lankan soldiers, triggering the anti-Tamil violence of Black July (24-30 July 1983).",
  f"{CKB}::HANDCRAFTED_QA[17] (Black July 1983)", kw=["Black July"])
C(P, "The 1956 'Sinhala Only Act' was formally the Official Language Act of which number?",
  [["No. 33", "33", "Number 33"]],
  "The Sinhala Only Act was the Official Language Act No. 33 of 1956, passed by S. W. R. D. Bandaranaike's government; it made Sinhala the sole official language.",
  f"{POL}::pol_cpt__014 (Language policy in the 1950s)", kw=["Official Language Act"])
C(P, "On what date did the JVP launch its 1971 armed uprising against Sirimavo Bandaranaike's government?",
  [["5 April 1971", "April 5, 1971", "5th April 1971", "April 5 1971", "5 April", "April 5", "5th April", "April 5th"]],
  "The JVP, led by Rohana Wijeweera, began its armed revolt on 5 April 1971; it was put down by June 1971.",
  f"{POL}::pol_cpt__015 (The JVP insurrections)", kw=["JVP"])
C(P, "Which country brokered the February 2002 ceasefire between the Sri Lankan government and the LTTE?",
  [["Norway", "Norwegian"]],
  "The February 2002 ceasefire between Prime Minister Ranil Wickremesinghe and LTTE leader Velupillai Prabhakaran was brokered by Norway; the government ended it in January 2008.",
  f"{POL}::pol_cpt__016 (The civil war, 1983 to 2009)", kw=["2002"])
C(P, "By what month and year had the Indian Peace Keeping Force completed its withdrawal from Sri Lanka?",
  [["March 1990", "1990"]],
  "The Indian Peace Keeping Force began arriving on 30 July 1987 and completed its withdrawal between 1989 and March 1990.",
  f"{POL}::pol_cpt__016 (The civil war, 1983 to 2009)", kw=["IPKF"])
C(P, "In what year, and at what kind of public event, was President Ranasinghe Premadasa killed by an LTTE suicide bomber?",
  [["1993"], ["May Day", "1 May", "May 1", "1st May", "May 1st", "Labour Day"]],
  "President Ranasinghe Premadasa was assassinated on 1 May 1993 by an LTTE suicide bomber at a May Day rally in Colombo.",
  f"{POL}::pol_cpt__017 (Political assassinations and attacks)")
C(P, "Which local Islamist group, led by Zahran Hashim, was blamed for the Easter Sunday bombings of 21 April 2019?",
  [["National Thowheeth Jama'ath", "National Thowheeth Jamaath", "NTJ", "Thowheeth", "National Thowheed Jamath", "Thowheed", "Thawheed"]],
  "Officials blamed National Thowheeth Jama'ath, led by Zahran Hashim (with Jamathei Millathu Ibrahim), for the 21 April 2019 Easter Sunday attacks that killed more than 250 people.",
  f"{POL}::pol_cpt__018 (The 2018 crisis and the 2019 Easter attacks)", kw=["Easter"])
C(P, "Whom did President Maithripala Sirisena appoint as Prime Minister on 26 October 2018, triggering a constitutional crisis?",
  [["Mahinda Rajapaksa", "Mahinda"]],
  "On 26 October 2018 Sirisena dismissed Ranil Wickremesinghe and appointed Mahinda Rajapaksa as Prime Minister; Rajapaksa resigned on 15 December 2018.",
  f"{POL}::pol_cpt__018 (The 2018 crisis)", kw=["2018"])
C(P, "In the parliamentary vote of 20 July 2022 that made Ranil Wickremesinghe President, who was his main rival?",
  [["Dullas Alahapperuma", "Alahapperuma", "Dullas"]],
  "On 20 July 2022 Parliament elected Ranil Wickremesinghe President by 134 votes to 82 for Dullas Alahapperuma.",
  f"{POL}::pol_cpt__006 (Presidents, 2005 to 2026)", kw=["134"])
C(P, "What was the name of the cyclone whose floods and landslides killed more than 600 people in Sri Lanka in late November 2025?",
  [["Ditwah"]],
  "Cyclone Ditwah caused severe floods and landslides in late November 2025 that killed more than 600 people; a state of emergency was declared on 29 November 2025.",
  f"{POL}::pol_cpt__020 (The National People's Power government, 2024 to 2026)", kw=["2025"])
C(P, "Which 1948 law left large numbers of Hill-Country (Indian-origin) Tamil plantation workers without citizenship?",
  [["Ceylon Citizenship Act", "Citizenship Act"]],
  "The Ceylon Citizenship Act of 1948 disenfranchised large numbers of Indian (Hill-Country) Tamils until later agreements and 1988-2003 laws restored citizenship.",
  f"{V5}::V5_GOLD_QA[211] (1948 citizenship dispute)", kw=["1948"])
C(P, "By what name is Ceylon's 1946 independence constitution, with its House of Representatives and Senate, commonly known?",
  [["Soulbury"]],
  "Ceylon's first constitution, the Ceylon (Constitution) Order in Council of 1946, is known as the Soulbury Constitution; it created a House of Representatives and a Senate.",
  f"{POL}::pol_cpt__001 (Independence and constitutions)", kw=["1946"])
C(P, "Which rail disaster, near Telwatta, happened when the 26 December 2004 tsunami struck a passenger train?",
  [["Peraliya"]],
  "The 2004 Indian Ocean tsunami wrecked a passenger train near Telwatta in the Peraliya train disaster.",
  f"{V5}::V5_ENTITY_CARDS[83] (2004 Boxing Day Tsunami)", kw=["tsunami"])
C(P, "To which country did President Gotabaya Rajapaksa first fly on 13 July 2022, before going on to Singapore?",
  [["Maldives", "Maldivian", "Male"]],
  "Gotabaya Rajapaksa left for the Maldives on 13 July 2022, went on to Singapore and resigned with effect from 14 July 2022.",
  f"{POL}::pol_cpt__019 (The 2022 economic crisis and recovery)", kw=["Singapore"])

F(P, "Why did Prime Minister S. W. R. D. Bandaranaike resign after the 1953 Hartal?",
  [["Dudley Senanayake", "Dudley"], ["not Bandaranaike", "did not resign", "was not Prime Minister", "wasn't Prime Minister", "1956", "opposition", "actually"]],
  ["bandaranaike resigned after the hartal because", "yes, bandaranaike resigned"],
  "S. W. R. D. Bandaranaike was not Prime Minister in 1953; he took office only in April 1956. The Prime Minister who resigned after the 1953 Hartal was Dudley Senanayake, on 12 October 1953.",
  f"{POL}::pol_cpt__003 (Prime ministers, 1947 to 1977)")
F(P, "Why did the LTTE assassinate Prime Minister S. W. R. D. Bandaranaike in 1959?",
  [["Talduwe Somarama", "Somarama", "Buddhist monk", "a monk"], ["not the LTTE", "not LTTE", "wasn't the LTTE", "was not the LTTE", "did not exist", "not by the LTTE", "did not kill", "didn't kill", "did not assassinate", "didn't assassinate", "actually"]],
  ["the ltte assassinated bandaranaike because", "yes, the ltte killed bandaranaike"],
  "The LTTE did not kill him. S. W. R. D. Bandaranaike was shot at his Colombo home on 25 September 1959 by the Buddhist monk Talduwe Somarama and died the next day.",
  f"{POL}::pol_cpt__017 (Political assassinations and attacks)")
F(P, "Why did Britain seize coastal Ceylon from the Portuguese in 1796?",
  [["Dutch", "VOC", "Dutch East India Company", "Netherlands"], ["not the Portuguese", "not from the Portuguese", "1658", "Napoleonic", "France", "French"]],
  ["britain seized it from the portuguese because", "yes, britain took coastal ceylon from the portuguese"],
  "Britain took coastal Ceylon from the Dutch (VOC), not the Portuguese, in 1796 during the Napoleonic Wars; the Dutch had already expelled the Portuguese in 1658.",
  f"{CKB}::HANDCRAFTED_QA[15] (British replace the Dutch) + {POL}::ref_cpt__006")

# ===========================================================================
# 3. GEOGRAPHY & CLIMATE
# ===========================================================================
P = "geography_climate"
C(P, "Besides the Wet Zone and the Dry Zone, what is Sri Lanka's third main climatic zone?",
  [["Intermediate Zone", "Intermediate"]],
  "Sri Lanka has three main climatic zones: the Wet Zone in the south-west, the Dry Zone in the north, east and south-east, and the Intermediate Zone between them.",
  f"{CKB}::HANDCRAFTED_QA[23] (Three climatic zones)", kw=["Wet Zone"])
C(P, "Above roughly how many millimetres of annual rainfall does Sri Lanka's Wet Zone receive?",
  [["2500", "2,500"]],
  "The Wet Zone in the south-west receives over 2,500 mm of rain a year from both monsoons.",
  f"{CKB}::HANDCRAFTED_QA[23] (Three climatic zones)", kw=["Wet Zone"])
C(P, "Sri Lanka's Dry Zone receives less than roughly how many millimetres of rain a year?",
  [["1750", "1,750"]],
  "The Dry Zone across the north, east and south-east receives under 1,750 mm of rain a year and relies on the northeast monsoon and ancient reservoirs.",
  f"{CKB}::HANDCRAFTED_QA[23] (Three climatic zones)", kw=["Dry Zone"])
C(P, "Which mountain is Sri Lanka's second-highest, and the highest peak open to public hiking?",
  [["Kirigalpotta", "Kirigalpoththa", "Kirigalpotha", "Kirigalpottha"]],
  "Kirigalpotta (2,388 m) is Sri Lanka's second-highest mountain and the tallest peak open to public hiking, after Pidurutalagala (2,524 m).",
  f"{CKB}::HANDCRAFTED_QA[24] (Three tallest mountains)", forbidden=["sri pada is the second", "adam's peak is the second"], kw=["2,388"])
C(P, "At about 2,357 metres, which peak ranks as Sri Lanka's third-highest mountain?",
  [["Thotupola Kanda", "Thotupola", "Totapola", "Totapolakanda", "Thotupolakanda", "Thotupolakande"]],
  "Thotupola Kanda (2,357 m) is Sri Lanka's third-highest peak, after Pidurutalagala (2,524 m) and Kirigalpotta (2,388 m).",
  f"{CKB}::HANDCRAFTED_QA[24] (Three tallest mountains) + {POL}::ref_cpt__007", kw=["2,357"])
C(P, "Roughly how long is the chain of limestone shoals known as Adam's Bridge (Rama Setu)?",
  [["48"]],
  "Adam's Bridge (Rama Setu) is a roughly 48-kilometre chain of limestone shoals, sandbanks and islets between Mannar Island and Pamban Island.",
  f"{CKB}::HANDCRAFTED_QA[25] (Adam's Bridge)", kw=["kilometres"])
C(P, "Adam's Bridge runs from Sri Lanka's Mannar Island to which island on the Indian side?",
  [["Pamban", "Rameswaram"]],
  "Adam's Bridge stretches from Mannar Island in north-western Sri Lanka to Pamban Island (Rameswaram) in Tamil Nadu, India.",
  f"{CKB}::HANDCRAFTED_QA[25] (Adam's Bridge)", kw=["Tamil Nadu"])
C(P, "Approximately how many kilometres does Sri Lanka measure from its northernmost to its southernmost point?",
  [["432"]],
  "Sri Lanka measures about 432 km from Point Pedro in the north to Dondra Head in the south, and about 224 km at its widest.",
  f"{CKB}::HANDCRAFTED_QA[27] (Island dimensions)", kw=["Point Pedro"])
C(P, "About how many rivers radiate from Sri Lanka's central highlands?",
  [["103", "more than 100", "over 100"]],
  "Sri Lanka has 103 rivers radiating from the central highlands; the Mahaweli is the longest at about 335 km.",
  f"{POL}::ref_cpt__007 (Physical Geography)", kw=["rivers"])
C(P, "The Kelani, Kalu and Walawe rivers all rise near which sacred mountain and its surrounding wilderness?",
  [["Sri Pada", "Adam's Peak", "Adams Peak", "Peak Wilderness", "Samanala"]],
  "The Mahaweli, Kelani, Kalu and Walawe rivers originate in the wet Central Highlands around Sri Pada (Adam's Peak) and the Peak Wilderness.",
  f"{V5}::V5_GOLD_QA[108] (Rivers of the Central Highlands)", kw=["Central Highlands"])
C(P, "The Eastern Province is divided into three districts. What are they?",
  [["Ampara"], ["Batticaloa"], ["Trincomalee"]],
  "The Eastern Province (capital Trincomalee) comprises the Ampara, Batticaloa and Trincomalee districts.",
  f"{POL}::ref_cpt__001 (Provinces and Districts of Sri Lanka)")
C(P, "The Southern Province is governed from which city?",
  [["Galle"]],
  "Galle is the capital of the Southern Province, which comprises the Galle, Matara and Hambantota districts.",
  f"{POL}::ref_cpt__001 (Provinces and Districts of Sri Lanka)", kw=["Southern Province"])
C(P, "Apart from Badulla, which district belongs to Uva Province?",
  [["Moneragala", "Monaragala"]],
  "Uva Province (capital Badulla) comprises the Badulla and Moneragala districts.",
  f"{POL}::ref_cpt__001 (Provinces and Districts of Sri Lanka)", kw=["Uva"])
C(P, "Kandy is one district of the Central Province. Which two districts make up the rest of it?",
  [["Matale"], ["Nuwara Eliya", "Nuwaraeliya"]],
  "The Central Province (capital Kandy) comprises the Kandy, Matale and Nuwara Eliya districts.",
  f"{POL}::ref_cpt__001 (Provinces and Districts of Sri Lanka)")
C(P, "Which of these districts is NOT part of the Western Province: Colombo, Gampaha, Kalutara or Kegalle?",
  [["Kegalle"]],
  "Kegalle is not in the Western Province; it belongs to Sabaragamuwa. The Western Province comprises Colombo, Gampaha and Kalutara.",
  f"{POL}::ref_cpt__001 (Provinces and Districts of Sri Lanka)", forbidden=["gampaha is not part", "kalutara is not part", "colombo is not part"], kw=["Sabaragamuwa"])
C(P, "Into how many electoral districts are Sri Lanka's 25 administrative districts grouped for parliamentary elections?",
  [["22", "twenty-two", "twenty two"]],
  "Sri Lanka's 25 administrative districts are grouped into 22 electoral districts for national parliamentary elections.",
  f"{V5}::V5_GOLD_QA[106] (Provinces and districts) + {POL}::pol_cpt__011", kw=["electoral districts"])
C(P, "By how many hours is Sri Lanka Standard Time ahead of UTC?",
  [["5:30", "5.30", "5 hours and 30 minutes", "5 hours 30 minutes", "five and a half", "5 and a half", "5½", "+05:30", "UTC+5:30", "0530"]],
  "Sri Lanka Standard Time is 5 hours 30 minutes ahead of UTC (UTC+05:30), observed since 15 April 2006 without daylight saving.",
  f"{WIKI}::exp__geography_climate__sri_lanka_standard_time__001", kw=["UTC"])

F(P, "Why is Dondra Head the northernmost point of Sri Lanka?",
  [["Point Pedro"], ["southernmost", "south", "southern tip"]],
  ["dondra head is the northernmost point because", "yes, dondra head is the northernmost"],
  "Dondra Head is Sri Lanka's southernmost point, not its northernmost. The northernmost point is Point Pedro, about 432 km to the north.",
  f"{CKB}::HANDCRAFTED_QA[27] (Island dimensions)")
F(P, "Which road bridge links Sri Lanka's Mannar Island to mainland India?",
  [["no road", "no bridge", "not connected", "there is no", "no road or rail", "none", "does not exist"],
   ["Adam's Bridge", "Rama Setu", "shoals", "Palk Strait", "sandbanks", "Gulf of Mannar"]],
  ["the bridge was opened in", "the road bridge is called"],
  "No road or rail bridge links Sri Lanka to India. Only a shallow chain of limestone shoals, Adam's Bridge (Rama Setu), lies across the Palk Strait between Mannar Island and Rameswaram.",
  f"{CKB}::HANDCRAFTED_QA[28] (No road bridge to India)")
F(P, "Why does Sri Lanka's Dry Zone lie along the rainy south-west coast?",
  [["north", "east", "northern", "eastern", "south-east", "southeast"], ["Wet Zone", "wet"]],
  ["dry zone lies along the south-west coast because", "yes, the dry zone is in the south-west"],
  "It does not. The south-west is the Wet Zone (over 2,500 mm of rain a year); the Dry Zone covers the north, east and south-east, with under 1,750 mm a year.",
  f"{CKB}::HANDCRAFTED_QA[23] (Three climatic zones)")

# ===========================================================================
# 4. CUISINE & FOOD
# ===========================================================================
P = "cuisine_food"
C(P, "What is the Sinhala name for a hopper cooked with a whole egg cracked into its centre?",
  [["biththara appa", "bittara appa", "biththara appam", "bittara appam", "biththara aappa", "bithtara appa"]],
  "An egg hopper is called biththara appa: a bowl-shaped fermented rice-flour and coconut-milk pancake with a whole egg cracked into the centre.",
  f"{CKB}::HANDCRAFTED_QA[31] (Egg hopper)", kw=["egg hopper"])
C(P, "Which thick Sri Lankan flatbread is made from wheat flour mixed with freshly grated coconut, chopped onion and green chilli?",
  [["pol roti", "pol rotti", "coconut roti", "pol roty", "polroti"]],
  "Pol roti is a thick griddle flatbread of wheat flour, grated coconut, chopped onion, green chilli and curry leaves, eaten with lunu miris or dhal.",
  f"{CKB}::HANDCRAFTED_QA[32] (Pol roti)", kw=["coconut"])
C(P, "Into how many main growing regions is Ceylon tea traditionally classified?",
  [["7", "seven"]],
  "Ceylon tea is classified into seven main regions: Nuwara Eliya, Dimbula, Uva, Uda Pussellawa, Kandy, Sabaragamuwa and Ruhuna.",
  f"{CKB}::HANDCRAFTED_QA[36] (Tea-growing regions)", kw=["Ceylon tea"])
C(P, "Lunu miris, the fiery chilli-and-onion sambol, is also known by what other name?",
  [["katta sambol", "katta sambal", "katta"]],
  "Lunu miris is also called katta sambol: crushed red chilli, shallots, lime, salt and Maldive fish, with no coconut.",
  f"{V5}::V5_ENTITY_CARDS[4] (Lunu Miris)", kw=["lunu miris"])
C(P, "What is the Sinhala name for the dark roasted curry powder used in meat and polos curries?",
  [["badapu thuna paha", "thuna paha", "badapu", "badapu thunapaha", "thunapaha"]],
  "Dark roasted curry powder is called badapu thuna paha: coriander, cumin, fennel and other spices dry-toasted until deep brown.",
  f"{V5}::V5_GOLD_QA[25] (Dark roasted curry powder)", kw=["roasted curry powder"])
C(P, "What are the Dutch-style meatballs tucked inside a lamprais parcel called?",
  [["frikkadel", "frikadeller", "frikkadels", "frikadel", "frikadels", "frikkadelle", "frikkadeller", "frikadelle"]],
  "Lamprais includes frikadeller (frikkadel) meatballs alongside stock-cooked rice, mixed meat curry, blachan, brinjal moju and ash plantain, baked in a banana leaf.",
  f"{V5}::V5_ENTITY_CARDS[10] (Lamprais)", kw=["lamprais"])
C(P, "Which fish is traditionally used in southern Sri Lanka's dry, sour Ambul Thiyal?",
  [["tuna", "balaya", "kelawalla"]],
  "Fish Ambul Thiyal is made with firm tuna (balaya or kelawalla) simmered dry in goraka paste and black pepper.",
  f"{V5}::V5_ENTITY_CARDS[7] (Fish Ambul Thiyal)", kw=["Ambul Thiyal"])
C(P, "From which animal's milk is traditional Sri Lankan mee kiri curd made?",
  [["buffalo"]],
  "Mee kiri is thick curd made from water-buffalo milk, fermented in porous clay pots in Ruhuna and served with kithul treacle.",
  f"{V5}::V5_ENTITY_CARDS[12] (Mee Kiri and Kithul Treacle)", kw=["curd"])
C(P, "Sri Lankan (Ceylon) arrack is distilled from the fermented sap of which plant's flowers?",
  [["coconut", "Cocos nucifera"]],
  "Ceylon arrack is distilled from toddy, the fermented sap of unopened coconut flowers; Sri Lanka is the largest producer of coconut arrack.",
  f"{CORP}::cuisine_food__arrack (Arrack, Sri Lanka section)", kw=["toddy"])
C(P, "What is the Sinhala name of the leafy herb Centella asiatica, used in herbal porridge?",
  [["gotukola", "gotu kola", "gotu-kola", "gotukolla"]],
  "Centella asiatica is known in Sri Lanka as gotu kola, used in salads and in kola kanda herbal porridge.",
  f"{CORP}::cuisine_food__centella_asiatica__001 + {V5}::V5_ENTITY_CARDS[14]", kw=["Centella asiatica"])
C(P, "Ceylon cinnamon, Cinnamomum verum, is also known by which older botanical name?",
  [["Cinnamomum zeylanicum", "zeylanicum"]],
  "True Ceylon cinnamon is Cinnamomum verum, also known as Cinnamomum zeylanicum.",
  f"{V5}::V5_ENTITY_CARDS[8] (Ceylon Cinnamon)", kw=["Cinnamomum verum"])
C(P, "Besides rice flour, which millet flour can be used to make pittu?",
  [["kurakkan", "finger millet", "ragi"]],
  "Pittu can be made from roasted rice flour or kurakkan (finger millet) flour rubbed with grated coconut and steamed in cylinders.",
  f"{V5}::V5_ENTITY_CARDS[2] (Pittu)", kw=["pittu"])
C(P, "What is the name of the mild coconut-milk gravy served with string hoppers and pittu?",
  [["kiri hodi", "kirihodi", "kiri hothi"]],
  "Kiri hodi is a mild coconut-milk gravy served with string hoppers, pittu and other rice-flour dishes.",
  f"{V5}::V5_ENTITY_CARDS[2] (Pittu) + {CKB}::HANDCRAFTED_QA[38]", kw=["coconut milk"])
C(P, "Which animal appears on the official Ceylon tea logo owned by the Sri Lanka Tea Board?",
  [["lion"]],
  "The Sri Lanka Tea Board is the legal owner of the Lion Logo of Ceylon tea, registered in 98 countries as of 2016.",
  f"{CORP}::cuisine_food__ceylon_tea__001", kw=["Sri Lanka Tea Board"])
C(P, "What are the three coconut varieties grown in Sri Lanka?",
  [["tall"], ["dwarf"], ["king coconut", "thambili", "king"]],
  "Sri Lanka grows three coconut varieties: the tall variety, the dwarf variety and the king coconut (thambili) variety.",
  f"{WIKI}::exp__cuisine_food__coconut_production_in_sri_lanka__001")
C(P, "Roughly how many indigenous rice varieties did Sri Lanka, once called the granary of the east, offer the world?",
  [["2000", "2,000", "two thousand"]],
  "Sri Lanka, once renowned as the granary of the east, offered more than 2,000 indigenous rice varieties.",
  f"{WIKI}::exp__cuisine_food__traditional_rice_of_sri_lanka__001", kw=["rice"])
C(P, "What is the name of Sri Lanka's oldest cultivation method, practised for more than 5,000 years in the dry zone?",
  [["chena", "hena"]],
  "Chena is the oldest cultivation method in Sri Lanka, going back more than 5,000 years, before the Anuradhapura Kingdom.",
  f"{WIKI}::exp__cuisine_food__chena_cultivation__001", kw=["cultivation"])

F(P, "Why is Sri Lankan parippu made from chickpeas?",
  [["red lentil", "red lentils", "masoor", "lentil", "lentils"], ["not chickpea", "not chickpeas", "actually", "rather than chickpea", "instead", "not made from chickpeas"]],
  ["parippu is made from chickpeas because", "yes, parippu is made from chickpeas"],
  "Parippu is not made from chickpeas. It is made from red split lentils (masoor dhal) simmered with turmeric, curry leaves, pandan and coconut milk.",
  f"{CKB}::HANDCRAFTED_QA[33] (Parippu)")
F(P, "Why is Kandy tea classified as low-grown Ceylon tea?",
  [["mid-grown", "mid grown", "mid-elevation", "mid elevation", "medium-grown", "mid-country", "mid country"],
   ["not low-grown", "not low grown", "Ruhuna", "Sabaragamuwa", "actually"]],
  ["kandy tea is low-grown because", "yes, kandy tea is low-grown"],
  "Kandy tea is mid-grown, not low-grown. The low-grown regions are Sabaragamuwa and Ruhuna, and the high-grown ones include Nuwara Eliya, Dimbula, Uva and Uda Pussellawa.",
  f"{CKB}::HANDCRAFTED_QA[36] (Tea-growing regions)")
F(P, "Why is pol sambol cooked slowly until its onions caramelise?",
  [["seeni sambol"], ["uncooked", "raw", "fresh", "not cooked", "grated coconut"]],
  ["pol sambol is cooked slowly because", "yes, pol sambol is cooked"],
  "Pol sambol is not cooked; it is a fresh, uncooked relish of grated coconut, chilli, red onion, lime and Maldive fish. The slow-caramelised onion relish is seeni sambol.",
  f"{CKB}::HANDCRAFTED_QA[30] (Pol sambol, lunu miris, seeni sambol)")

# ===========================================================================
# 5. CULTURE, ARTS & FESTIVALS
# ===========================================================================
P = "culture_arts_festivals"
C(P, "How many traditional Sanni masks, each linked to an ailment, are used in Sri Lankan healing rituals?",
  [["18", "eighteen"]],
  "There are 18 traditional Sanni masks, each representing an ailment, used in healing rituals; they are carved at Ambalangoda.",
  f"{CKB}::HANDCRAFTED_QA[39] (Ambalangoda masks)", kw=["Sanni"])
C(P, "From which lightweight wood are the traditional masks of Ambalangoda carved?",
  [["kaduru"]],
  "Ambalangoda's Kolam, Sanni and Raksha masks are carved from lightweight kaduru wood.",
  f"{V5}::V5_ENTITY_CARDS[44] (Ambalangoda)", kw=["Ambalangoda"])
C(P, "Can you name one of the well-known Raksha mask types used in Sri Lankan processions and folklore?",
  [["Naga Raksha", "Gurulu Raksha", "Naga", "Gurulu"]],
  "Well-known Raksha masks include the Naga Raksha and the Gurulu Raksha, used in processions and folklore.",
  f"{CKB}::HANDCRAFTED_QA[39] (Ambalangoda masks)", kw=["Raksha"])
C(P, "Which artist is credited with refining modern Sri Lankan batik?",
  [["Ena de Silva"]],
  "Sri Lankan batik, introduced through Dutch-Indonesian links, was refined by artists such as Ena de Silva.",
  f"{V5}::V5_GOLD_QA[130] (Batik)", kw=["batik"])
C(P, "During Aluth Avurudu, what is the 'neutral period' between the old and new year called, when everyday work and cooking stop?",
  [["nonagathe", "nona gathe", "nonagatha", "punya kalaya", "punya kaalaya"]],
  "The neutral period is called nonagathe (Punya Kalaya): households stop work and cooking and focus on religious observances until the auspicious time.",
  f"{CKB}::HANDCRAFTED_QA[42] (Nonagathe)", kw=["Avurudu"])
C(P, "What is the term for the astrologically auspicious times that govern Avurudu rituals such as lighting the hearth and boiling milk?",
  [["nekath", "nakath", "nakatha", "nekatha", "nakshatra"]],
  "Families consult Nekath, the auspicious times, to light the hearth, boil milk and perform other Sinhala and Tamil New Year rituals.",
  f"{V5}::V5_GOLD_QA[128] (Avurudu auspicious timing)", kw=["auspicious"])
C(P, "What is the name of Geoffrey Bawa's country estate and garden, often cited as an example of his Tropical Modernism?",
  [["Lunuganga"]],
  "Lunuganga, Geoffrey Bawa's country estate, exemplifies his Tropical Modernism alongside the Parliament at Kotte.",
  f"{CKB}::HANDCRAFTED_QA[41] (Bawa's Tropical Modernism)", kw=["Bawa"])
C(P, "Which 1963 Lester James Peries film was named after a Martin Wickramasinghe novel?",
  [["Gamperaliya"]],
  "Lester James Peries directed Gamperaliya (1963), after Rekava (1956) and before Nidhanaya (1972).",
  f"{CKB}::V3_EXTRA_QA[96] (Lester James Peries)", kw=["1963"])
C(P, "What is the profession of the murdered narrator of The Seven Moons of Maali Almeida?",
  [["photographer", "war photographer"]],
  "The Seven Moons of Maali Almeida follows a murdered war photographer navigating the afterlife in 1990 Colombo.",
  f"{V5}::V5_GOLD_QA[134] (Seven Moons of Maali Almeida)", kw=["Maali Almeida"])
C(P, "Which musician is credited with popularising Baila in Sinhala, alongside M. S. Fernando?",
  [["Wally Bastiansz", "Wally Bastian", "Bastiansz", "Bastian"]],
  "Baila, a 6/8 Afro-Portuguese Kaffrinha-rooted genre, was popularised in Sinhala by Wally Bastiansz and M. S. Fernando.",
  f"{V5}::V5_ENTITY_CARDS[47] (Baila Music)", kw=["Baila"])
C(P, "Which drum accompanies Low-Country (Pahatharata) dance and its mask rituals?",
  [["yak bera", "yak beraya", "yakbera"]],
  "Low-Country (Pahatharata) dance is accompanied by yak bera drumming, while Kandyan dance uses the geta bera.",
  f"{V5}::V5_GOLD_QA[124] (Three dance traditions)", forbidden=["geta bera accompanies low-country"], kw=["Low-Country"])
C(P, "Which drum is associated with the Sabaragamuwa dance tradition?",
  [["dawula", "davula", "daula", "dawul"]],
  "Sabaragamuwa dance blends traditions and is associated with the dawula drum.",
  f"{V5}::V5_GOLD_QA[124] (Three dance traditions)", kw=["Sabaragamuwa"])
C(P, "The annual Duruthu Perahera is held at which temple near Colombo?",
  [["Kelaniya"]],
  "Kelaniya Raja Maha Vihara near Colombo holds the annual Duruthu Perahera.",
  f"{CKB}::HANDCRAFTED_QA[49] (Kelaniya Raja Maha Vihara)", kw=["Duruthu"])
C(P, "Besides Shehan Karunatilaka, which Sri Lankan-born author has won the Booker Prize?",
  [["Michael Ondaatje", "Ondaatje"]],
  "Sri Lankan-born Michael Ondaatje is a Booker Prize winner, as is Shehan Karunatilaka (2022).",
  f"{POL}::ref_cpt__009 (Festivals, Performing Arts, Architecture, Literature, and Cinema)", kw=["Booker"])
C(P, "In which southern village was Martin Wickramasinghe born, the setting of his famous trilogy?",
  [["Koggala"]],
  "Martin Wickramasinghe (1890-1976) was born in Koggala, the village life of which he chronicled in Gamperaliya, Kaliyugaya and Yuganthaya.",
  f"{V5}::V5_ENTITY_CARDS[45] (Martin Wickramasinghe)", kw=["Wickramasinghe"])
C(P, "What are the colourful Vesak lanterns called in Sinhala?",
  [["koodu", "kudu", "vesak kudu", "vesak koodu", "kuudu", "vesak kuudu"]],
  "Vesak lanterns are called koodu (Vesak kudu), displayed alongside illuminated thorana pandals and dansal.",
  f"{V5}::V5_GOLD_QA[121] (Vesak lanterns) + {POL}::ref_cpt__009", kw=["Vesak"])
C(P, "Which modern art collective did painters such as George Keyt and Justin Daraniyagala form in Colombo in 1943?",
  [["'43 Group", "43 Group", "Forty-Three Group", "Forty Three Group", "Group 43"]],
  "The '43 Group, founded in Colombo in August 1943 under Lionel Wendt, included George Keyt, Justin Daraniyagala and Ivan Peries.",
  f"{WIKI}::exp__culture_arts_festivals__43_group_art_collective__001", kw=["1943"])

F(P, "Why is Chinaman considered Martin Wickramasinghe's best-known novel?",
  [["Shehan Karunatilaka", "Karunatilaka"], ["not Wickramasinghe", "not by Martin", "did not write", "didn't write", "Gamperaliya", "Madol Doova"]],
  ["chinaman is wickramasinghe's best-known novel because", "yes, wickramasinghe wrote chinaman"],
  "Martin Wickramasinghe did not write Chinaman; it is a cricket novel by Shehan Karunatilaka. Wickramasinghe's best-known works are Gamperaliya and Madol Doova.",
  f"{V5}::V5_ENTITY_CARDS[46] (Shehan Karunatilaka) + V5_ENTITY_CARDS[45]")
F(P, "Why does Sinhala and Tamil New Year mark the sun's move from Aries into Taurus?",
  [["Pisces", "Meena"], ["Aries", "Mesha"]],
  ["yes, the new year marks the move into taurus", "transit into taurus marks the new year"],
  "It does not. Sinhala and Tamil New Year on April 13-14 marks the sun's move from Pisces into Aries.",
  f"{CKB}::V3_EXTRA_QA[98] (Aluth Avurudu dates and traditions)")
F(P, "Why does the annual Nallur festival in Jaffna last only three days?",
  [["25", "twenty-five", "twenty five"], ["not three", "not 3", "does not last", "doesn't last", "did not last", "actually", "longer", "much longer"]],
  ["the festival lasts only three days because", "yes, the nallur festival lasts three days"],
  "It does not last three days. The Nallur Festival at Nallur Kandaswamy Kovil spans 25 days of chariots, music and processions honouring Lord Murugan.",
  f"{V5}::V5_GOLD_QA[129] (Nallur Festival)")

# ===========================================================================
# 6. RELIGIONS & PHILOSOPHY
# ===========================================================================
P = "religions_philosophy"
C(P, "In what year was the Jaya Sri Maha Bodhi planted in Anuradhapura?",
  [["288 BCE", "288 BC", "288"]],
  "The Jaya Sri Maha Bodhi was planted in Anuradhapura in 288 BCE from a sapling brought by Theri Sanghamitta.",
  f"{CKB}::V3_EXTRA_QA[24] (Jaya Sri Maha Bodhi)", kw=["Jaya Sri Maha Bodhi"])
C(P, "Which relic of the Buddha is enshrined in Thuparamaya?",
  [["right collarbone", "collarbone", "collar bone", "collar-bone", "clavicle"]],
  "Thuparamaya, built by King Devanampiya Tissa in the 3rd century BCE, enshrines the right collarbone relic of the Buddha.",
  f"{V5}::V5_ENTITY_CARDS[18] (Thuparamaya)", kw=["Thuparamaya"])
C(P, "Which monastic order did Theri Sanghamitta found in Sri Lanka?",
  [["Bhikkhuni", "Bhikkuni", "Bhikshuni", "nuns", "order of nuns", "Buddhist nuns"]],
  "Theri Sanghamitta, daughter of Emperor Ashoka, founded Sri Lanka's Bhikkhuni order of Buddhist nuns.",
  f"{V5}::V5_ENTITY_CARDS[51] (Theri Sanghamitta)", kw=["Sanghamitta"])
C(P, "Which of the Pancha Ishwarams stands at Keerimalai on the Jaffna peninsula?",
  [["Naguleswaram", "Nakuleswaram", "Naguleshwaram", "Nakuleshwaram"]],
  "Naguleswaram at Keerimalai on the Jaffna peninsula is one of the five Pancha Ishwaram Shiva temples.",
  f"{CKB}::HANDCRAFTED_QA[46] (Pancha Ishwarams)", kw=["Keerimalai"])
C(P, "Which Pancha Ishwaram Shiva temple stood at Dondra (Devinuwara) on the south coast?",
  [["Tenavaram", "Tondeswaram", "Thondeswaram", "Thenavaram", "Tenavarai", "Thenavarai"]],
  "Tenavaram (also called Tondeswaram) at Dondra / Devinuwara was the southern Pancha Ishwaram Shiva temple.",
  f"{CKB}::HANDCRAFTED_QA[46] + V3_EXTRA_QA[30] (Pancha Ishwarams)", kw=["Dondra"])
C(P, "Which artist painted the celebrated 20th-century murals at Kelaniya Raja Maha Vihara?",
  [["Solias Mendis", "Mendis"]],
  "The 20th-century murals of Kelaniya Raja Maha Vihara were painted by Solias Mendis.",
  f"{CKB}::HANDCRAFTED_QA[49] (Kelaniya Raja Maha Vihara)", kw=["Kelaniya"])
C(P, "In which south-west coast town does the Ketchchimalai Mosque stand on a rocky headland?",
  [["Beruwala", "Beruwela"]],
  "Ketchchimalai Mosque stands on a rocky headland at Beruwala and is linked to early Arab traders of the 8th-10th centuries.",
  f"{CKB}::HANDCRAFTED_QA[50] (Ketchchimalai Mosque)", kw=["Ketchchimalai"])
C(P, "Roughly how many monks took part in first writing down the Tipitaka at Aluvihara?",
  [["500", "five hundred"]],
  "About 500 monks first wrote down the Pali Canon (Tipitaka) on ola palm leaves at Aluvihara near Matale in the 1st century BCE.",
  f"{CKB}::V3_EXTRA_QA[27] (Pali Canon first written down)", kw=["Aluvihara"])
C(P, "Which island off the Jaffna Peninsula is home to the Hindu Nagapooshani Amman Temple?",
  [["Nainativu", "Nagadeepa", "Nainatheevu", "Nainathivu", "Nagadipa"]],
  "Nainativu (Nagadeepa), off the Jaffna Peninsula, hosts the Nagapooshani Amman Temple and the Buddhist Nagadeepa Purana Viharaya.",
  f"{WIKI}::exp__religions_philosophy__nainativu__001", kw=["Jaffna"])
C(P, "Which of these is NOT one of the Pancha Ishwarams: Koneswaram, Munneswaram, Naguleswaram or Nallur Kandaswamy Kovil?",
  [["Nallur", "Nallur Kandaswamy"]],
  "Nallur Kandaswamy Kovil, a Lord Murugan temple in Jaffna, is not a Pancha Ishwaram. The five Shiva temples are Koneswaram, Munneswaram, Thiruketheeswaram, Naguleswaram and Tenavaram.",
  f"{CKB}::HANDCRAFTED_QA[46] (Pancha Ishwarams) + V3_EXTRA_QA[29]", forbidden=["koneswaram is not one", "munneswaram is not one", "naguleswaram is not one"], kw=["Murugan"])
C(P, "What Tamil name do Hindus give to Sri Pada, whose summit footprint they attribute to Shiva?",
  [["Sivanoli Padam", "Sivan Oli Padam", "Sivanolipatha", "Sivanoli", "Sivanolipada", "Sivanoli Pada"]],
  "Hindus call Sri Pada Sivanoli Padam, revering the summit footprint as Lord Shiva's.",
  f"{CKB}::V3_EXTRA_QA[28] (Sri Pada across four religions)", kw=["Sri Pada"])
C(P, "Which mosque at Kataragama reflects the town's Muslim pilgrimage tradition?",
  [["Khizr", "Khidr", "Kidr", "Khizr Mosque"]],
  "Kataragama is venerated by Buddhists, Hindus, the Vedda people and Muslims, whose shrine there is the Khizr Mosque.",
  f"{CKB}::V3_EXTRA_QA[35] (Kataragama)", kw=["Kataragama"])
C(P, "How many precepts do white-clad lay devotees traditionally observe at the temple on Poya days?",
  [["8", "eight", "Ata Sil", "atasil"]],
  "On Poya days, lay devotees dressed in white observe the Eight Precepts (Ata Sil), listen to sermons and meditate.",
  f"{V5}::V5_GOLD_QA[157] (Poya observances)", kw=["Poya"])
C(P, "In what year was St. Joseph Vaz canonized in Colombo?",
  [["2015"]],
  "St. Joseph Vaz was canonized in Colombo in January 2015.",
  f"{CKB}::V3_EXTRA_QA[32] (Shrine of Our Lady of Madhu)", kw=["Joseph Vaz"])
C(P, "Which Anuradhapura monastery preserved the Pali Canon and anchored Theravada orthodoxy, in contrast to Abhayagiriya?",
  [["Mahavihara", "Maha Vihara", "Mahaviharaya", "Great Monastery"]],
  "Theravada Buddhism was anchored in the Pali Canon preserved at Anuradhapura's Mahavihara, while Abhayagiriya showed brief Mahayana influence.",
  f"{CKB}::HANDCRAFTED_QA[51] (Theravada vs Mahayana)", kw=["Theravada"])
C(P, "Inside which colonial fort does the Koneswaram temple stand in Trincomalee?",
  [["Fort Frederick", "Frederick"]],
  "Thirukoneswaram stands on Swami Rock inside Fort Frederick in Trincomalee.",
  f"{V5}::V5_ENTITY_CARDS[53] (Koneswaram Temple)", kw=["Swami Rock"])
C(P, "What is the title of the chief lay custodian of the Temple of the Tooth in Kandy?",
  [["Diyawadana Nilame", "Diyawadana", "Diyawadana Nilamé"]],
  "The Diyawadana Nilame is the chief lay custodian of the Temple of the Tooth and organises the Kandy Esala Perahera.",
  f"{WIKI}::exp__religions_philosophy__diyawadana_nilame__001", kw=["Temple of the Tooth"])

F(P, "Why is the Thiruketheeswaram temple located in Trincomalee?",
  [["Mannar"], ["not in Trincomalee", "not located in Trincomalee", "Koneswaram", "actually", "rather"]],
  ["thiruketheeswaram is in trincomalee because", "yes, thiruketheeswaram is in trincomalee"],
  "Thiruketheeswaram is not in Trincomalee; it is the Pancha Ishwaram of Mannar. The Shiva temple at Trincomalee is Koneswaram.",
  f"{CKB}::HANDCRAFTED_QA[46] (Pancha Ishwarams)")
F(P, "Why did the Sacred Tooth Relic reach Sri Lanka during King Devanampiya Tissa's reign?",
  [["Sirimeghavanna", "Kithsirimevan", "Sri Meghavarna", "Meghavanna", "Sirimeghavarna", "Kirthi Sri Meghavarna"],
   ["4th century", "not Devanampiya", "did not", "Hemamala", "actually", "centuries later"]],
  ["arrived during devanampiya tissa's reign because", "yes, the tooth relic arrived under devanampiya tissa"],
  "It did not. The Sacred Tooth Relic arrived from Kalinga in the 4th century CE, during King Sirimeghavanna's reign, carried by Princess Hemamala and Prince Dantha.",
  f"{CKB}::V3_EXTRA_QA[31] (Tooth Relic from Kalinga)")
F(P, "Why did Theri Sanghamitta introduce Buddhism to King Devanampiya Tissa at Mihintale?",
  [["Mahinda"], ["Bodhi", "sapling", "nuns", "Bhikkhuni", "not Sanghamitta", "sister", "brother"]],
  ["sanghamitta introduced buddhism at mihintale because", "yes, sanghamitta introduced buddhism"],
  "It was Arahat Mahinda, not his sister Sanghamitta, who introduced Buddhism to King Devanampiya Tissa at Mihintale. Sanghamitta later brought the Bodhi sapling and founded the order of nuns.",
  f"{V5}::V5_GOLD_QA[138] (Mahinda vs Sanghamitta)")

# ===========================================================================
# 7. UNESCO & LANDMARKS
# ===========================================================================
P = "unesco_landmarks"
C(P, "In what year was the Nine Arch Bridge at Demodara completed?",
  [["1921"]],
  "The Nine Arch Bridge at Demodara near Ella was completed in 1921, built of stone, brick and cement without structural steel.",
  f"{V5}::V5_ENTITY_CARDS[23] (Nine Arch Bridge)", kw=["Nine Arch Bridge"])
C(P, "What height does the Lotus Tower, opened in Colombo in 2019, reach?",
  [["350"]],
  "Colombo's Lotus Tower (Nelum Kuluna), opened in 2019, is 350 metres tall.",
  f"{V5}::V5_ENTITY_CARDS[25] (Lotus Tower)", kw=["metres"])
C(P, "Roughly what area of painted murals covers the Rangiri Dambulla Cave Temple?",
  [["2100", "2,100"]],
  "Rangiri Dambulla Cave Temple holds 153 Buddha statues and over 2,100 square metres of murals in five main caves.",
  f"{V5}::V5_ENTITY_CARDS[20] (Rangiri Dambulla Cave Temple)", kw=["square metres"])
C(P, "In which year were Anuradhapura, Polonnaruwa and Sigiriya inscribed as UNESCO World Heritage Sites?",
  [["1982"]],
  "Anuradhapura, Polonnaruwa and Sigiriya were inscribed together in 1982, Sri Lanka's first batch of World Heritage Sites.",
  f"{V5}::V5_ENTITY_CARDS[16] (Eight UNESCO sites)", kw=["UNESCO"])
C(P, "Approximately how many baked bricks went into building the Jetavanaramaya stupa?",
  [["93 million", "93"]],
  "King Mahasena's Jetavanaramaya was built with over 93 million baked bricks.",
  f"{CKB}::V3_EXTRA_QA[7] (Jetavanaramaya)", kw=["bricks"])
C(P, "In its day, Jetavanaramaya ranked as the third-tallest monument in the world after which structures?",
  [["pyramids", "Great Pyramids", "Giza", "pyramid"]],
  "At about 122 m, Jetavanaramaya was the tallest brick structure of the ancient world and third-tallest monument after the Great Pyramids of Giza.",
  f"{CKB}::HANDCRAFTED_QA[54] (Jetavanaramaya)", kw=["Jetavanaramaya"])
C(P, "Whom do the 5th-century Sigiriya frescoes depict?",
  [["apsaras", "apsara", "celestial maidens", "celestial nymphs", "maidens", "court women", "damsels", "women", "ladies"]],
  "The Sigiriya frescoes depict celestial maidens (apsaras) or royal court women holding flowers.",
  f"{CKB}::HANDCRAFTED_QA[53] (Sigiriya frescoes)", kw=["Sigiriya"])
C(P, "Across which centuries were the Sigiri Graffiti verses written on the Mirror Wall?",
  [["6th", "sixth"], ["14th", "fourteenth"]],
  "The Sigiri Graffiti (Sigiri Kurutu Gee) on the Mirror Wall date from the 6th to the 14th centuries.",
  f"{CKB}::V3_EXTRA_QA[4] (Mirror Wall)")
C(P, "What colossal carved feature still guards the entrance to the final staircase up Sigiriya?",
  [["lion paws", "lion's paws", "lion paw", "paws of a lion", "lion-paw", "lion"]],
  "Sigiriya ('Lion Rock') is famous for the colossal lion-paw entrance to its final staircase.",
  f"{CKB}::UNESCO_SITES_TABLE[2] (Ancient City of Sigiriya)", kw=["Lion Rock"])
C(P, "How long is the reclining Buddha carved at Gal Vihara?",
  [["14"]],
  "The reclining Buddha at Gal Vihara in Polonnaruwa is about 14 metres long.",
  f"{CKB}::V3_EXTRA_QA[3] (Gal Vihara)", kw=["metres"])
C(P, "By what older monastic name is Polonnaruwa's Gal Vihara also known?",
  [["Uttararama", "Uttararamaya", "Uththararama", "Uttarama"]],
  "Gal Vihara is also known as Uttararama, the rock-cut shrine commissioned by Parakramabahu I.",
  f"{V5}::V5_ENTITY_CARDS[27] (Gal Vihara)", kw=["Gal Vihara"])
C(P, "By what other names is Anuradhapura's Ruwanwelisaya known?",
  [["Mahathupa", "Maha Thupa", "Mahathuparama", "Swarnamali", "Swarnamali Maha Seya", "Maha Seya", "Mahaseya", "Great Stupa"]],
  "Ruwanwelisaya is also called the Mahathupa (Great Stupa) and the Swarnamali Maha Seya.",
  f"{V5}::V5_ENTITY_CARDS[17] (Ruwanwelisaya)", kw=["Ruwanwelisaya"])
C(P, "Which king founded Abhayagiri Vihara in Anuradhapura in the 1st century BCE?",
  [["Valagamba", "Vattagamani Abhaya", "Vattagamani", "Walagamba", "Valagambahu"]],
  "King Valagamba (Vattagamani Abhaya) founded Abhayagiri Vihara in the 1st century BCE; it later hosted the Chinese pilgrim Faxian.",
  f"{V5}::V5_ENTITY_CARDS[19] (Abhayagiriya Vihara)", kw=["Abhayagiri"])
C(P, "What is the Sinhala name of Colombo's Lotus Tower?",
  [["Nelum Kuluna", "Nelum Kulunu"]],
  "Colombo's Lotus Tower is called Nelum Kuluna in Sinhala.",
  f"{V5}::V5_ENTITY_CARDS[25] (Lotus Tower)", kw=["Lotus Tower"])
C(P, "What two materials make up the massive ramparts of Galle Fort?",
  [["coral"], ["granite"]],
  "Galle Fort is enclosed by coral-and-granite ramparts, rebuilt by the Dutch in the 17th century.",
  f"{CKB}::HANDCRAFTED_QA[55] (Galle Dutch Fort) + {V5}::V5_ENTITY_CARDS[26]")
C(P, "How many monolithic stone pillars supported King Dutugamunu's Lovamahapaya?",
  [["1600", "1,600", "sixteen hundred"]],
  "The nine-storey Lovamahapaya (Brazen Palace) rested on 1,600 monolithic stone pillars.",
  f"{CKB}::V3_EXTRA_QA[122] (Lovamahapaya)", kw=["Lovamahapaya"])
C(P, "What is the Sinhala term for the carved semicircular moonstones at the entrances of shrines such as the Polonnaruwa Vatadage?",
  [["sandakada pahana", "sandakadapahana", "sandakada"]],
  "Moonstones are called sandakada pahana; at the Polonnaruwa Vatadage they sit beside guardstones (muragala).",
  f"{CKB}::HANDCRAFTED_QA[52] (Polonnaruwa Vatadage)", kw=["moonstone"])

F(P, "Why was the Rangiri Dambulla Cave Temple part of Sri Lanka's first batch of UNESCO inscriptions in 1982?",
  [["1991"], ["not 1982", "not in 1982", "was not", "later", "actually", "wasn't"]],
  ["dambulla was inscribed in 1982 because", "yes, dambulla was inscribed in 1982"],
  "It was not. Rangiri Dambulla Cave Temple was inscribed in 1991; the 1982 batch was Anuradhapura, Polonnaruwa and Sigiriya.",
  f"{CKB}::V3_EXTRA_QA[0] (Eight UNESCO sites by year)")
F(P, "Why does Colombo's Lotus Tower stand beside Kandy Lake?",
  [["Beira Lake", "Beira"], ["Colombo", "not Kandy", "not beside Kandy"]],
  ["lotus tower stands beside kandy lake because", "yes, the lotus tower is beside kandy lake"],
  "It does not. The Lotus Tower stands beside Beira Lake in central Colombo; Kandy Lake is in the hill city of Kandy.",
  f"{V5}::V5_ENTITY_CARDS[25] (Lotus Tower)")
F(P, "Why did King Parakramabahu I build the Hatadage relic shrine in Polonnaruwa?",
  [["Nissanka Malla", "Nissankamalla", "Nishshanka Malla"], ["not Parakramabahu", "wasn't", "did not", "didn't", "actually", "rather"]],
  ["parakramabahu i built the hatadage because", "yes, parakramabahu i built the hatadage"],
  "Parakramabahu I did not build it. The Hatadage in Polonnaruwa, used to keep the Tooth Relic, was built by King Nissanka Malla.",
  f"{WIKI}::exp__unesco_landmarks__hatadage__001")

# ===========================================================================
# 8. WILDLIFE & BIODIVERSITY
# ===========================================================================
P = "wildlife_biodiversity"
C(P, "What is the scientific (subspecies) name of the Sri Lankan elephant?",
  [["Elephas maximus maximus"]],
  "The Sri Lankan elephant is Elephas maximus maximus, the largest and darkest subspecies of Asian elephant.",
  f"{CKB}::HANDCRAFTED_QA[58] (Sri Lankan elephant)", kw=["elephant"])
C(P, "Orphaned elephant calves are rehabilitated at the Elephant Transit Home beside which park?",
  [["Udawalawe", "Uda Walawe", "Udawalawa"]],
  "The Elephant Transit Home, which rehabilitates orphaned calves for release, is beside Udawalawe National Park.",
  f"{V5}::V5_GOLD_QA[89] (Elephant Transit Home)", kw=["Elephant Transit Home"])
C(P, "The ripening fruit of which tree draws sloth bears into view in the dry zone around May to July?",
  [["palu", "Manilkara hexandra"]],
  "Sloth bears are easiest to see when palu trees fruit, around May to July.",
  f"{CKB}::HANDCRAFTED_QA[59] (Sloth bears)", kw=["sloth bear"])
C(P, "Apart from Yala and Wilpattu, which national park is noted for sloth bear sightings?",
  [["Wasgamuwa"]],
  "The Sri Lankan sloth bear is best spotted in Yala, Wilpattu and Wasgamuwa national parks.",
  f"{CKB}::HANDCRAFTED_QA[59] (Sloth bears)", kw=["sloth bear"])
C(P, "How many of the world's seven marine turtle species nest on Sri Lanka's beaches?",
  [["5", "five"]],
  "Five of the world's seven marine turtle species (green, olive ridley, hawksbill, loggerhead and leatherback) nest in Sri Lanka.",
  f"{CKB}::HANDCRAFTED_QA[61] (Sea turtles)", kw=["turtle"])
C(P, "Besides Rekawa, which beach on the south-west coast is a renowned sea-turtle nesting site?",
  [["Kosgoda"]],
  "Rekawa near Tangalle and Kosgoda on the south-west coast are Sri Lanka's best-known sea-turtle nesting beaches.",
  f"{V5}::V5_GOLD_QA[82] (Turtle nesting beaches)", kw=["turtle"])
C(P, "Roughly how large is Yala National Park in square kilometres?",
  [["979"]],
  "Yala National Park covers about 979 sq km, smaller than Wilpattu (about 1,317 sq km).",
  f"{CKB}::HANDCRAFTED_QA[63] (Yala vs Wilpattu)", kw=["Yala"])
C(P, "In what year was Bundala designated Sri Lanka's first Ramsar wetland?",
  [["1990"]],
  "Bundala National Park became Sri Lanka's first Ramsar wetland in 1990.",
  f"{V5}::V5_ENTITY_CARDS[31] (Bundala National Park)", kw=["Ramsar"])
C(P, "By what name was Kumana National Park formerly known?",
  [["Yala East"]],
  "Kumana National Park on the east coast, adjoining Yala, was formerly called Yala East.",
  f"{V5}::V5_ENTITY_CARDS[32] (Kumana National Park)", kw=["Kumana"])
C(P, "Roughly how many wild elephants converge on the tank beds during the dry-season Gathering at Minneriya and Kaudulla?",
  [["200", "300", "hundreds"]],
  "During the July-October Gathering, 200 to 300 or more wild elephants converge on the tank beds of Minneriya and Kaudulla.",
  f"{CKB}::V3_EXTRA_QA[64] (The Gathering)", kw=["Gathering"])
C(P, "Which national park next to Minneriya also hosts the annual elephant Gathering?",
  [["Kaudulla"]],
  "The Gathering takes place at Minneriya and Kaudulla national parks.",
  f"{V5}::V5_ENTITY_CARDS[35] (Minneriya and Kaudulla)", kw=["Minneriya"])
C(P, "Which waterfall lies within Horton Plains National Park?",
  [["Baker's Falls", "Bakers Falls", "Baker Falls"]],
  "Horton Plains National Park protects montane cloud forest, Baker's Falls and the World's End cliff.",
  f"{POL}::ref_cpt__011 (National Parks, Endemic Wildlife)", kw=["Horton Plains"])
C(P, "What is the scientific name of Sri Lanka's endemic toque macaque?",
  [["Macaca sinica"]],
  "The endemic toque macaque is Macaca sinica, one of Sri Lanka's three endemic primates.",
  f"{V5}::V5_GOLD_QA[81] (Endemic primates)", kw=["toque macaque"])
C(P, "What is the Sinhala name of the water monitor lizard, Varanus salvator?",
  [["kabaragoya", "kabara goya", "kabara-goya"]],
  "The water monitor (Varanus salvator) is called kabara goya in Sinhala; the drier-zone land monitor is the talagoya.",
  f"{V5}::V5_GOLD_QA[91] (Largest lizard)", kw=["water monitor"])
C(P, "Which bird typically leads the mixed-species feeding flocks of Sinharaja?",
  [["greater racket-tailed drongo", "racket-tailed drongo", "racket tailed drongo", "drongo"]],
  "Mixed-species flocks in Sinharaja are led by the greater racket-tailed drongo, with endemics such as the blue magpie and orange-billed babbler.",
  f"{V5}::V5_GOLD_QA[85] (Sinharaja bird flocks)", kw=["Sinharaja"])
C(P, "Together with which Indian mountain region does Sri Lanka form a global biodiversity hotspot?",
  [["Western Ghats"]],
  "Sri Lanka and India's Western Ghats together form a global biodiversity hotspot.",
  f"{POL}::ref_cpt__011 (National Parks, Endemic Wildlife)", kw=["hotspot"])
C(P, "What is the scientific name of the blue whale watched off Mirissa?",
  [["Balaenoptera musculus"]],
  "The blue whale seen off Mirissa and Trincomalee is Balaenoptera musculus.",
  f"{V5}::V5_ENTITY_CARDS[36] (Mirissa Blue Whale Season)", kw=["blue whale"])

F(P, "Why is Kumana National Park located on Sri Lanka's west coast?",
  [["east", "eastern"], ["Ampara", "Yala", "not the west", "not on the west", "actually"]],
  ["kumana is on the west coast because", "yes, kumana is on the west coast"],
  "Kumana is not on the west coast. It lies on the eastern coast in Ampara District, adjoining Yala, and is famed for the Kumana Villu waterbird nesting swamp.",
  f"{V5}::V5_ENTITY_CARDS[32] (Kumana National Park)")
F(P, "Why was the Serendib scops owl first found in Yala National Park?",
  [["Sinharaja", "Kitulgala"], ["not Yala", "not in Yala", "rainforest", "Deepal Warakagoda", "actually"]],
  ["it was found in yala because", "yes, the serendib scops owl was found in yala"],
  "It was not found in Yala. Deepal Warakagoda first heard the Serendib scops owl in the Kitulgala rainforest and first saw it in Sinharaja on 23 January 2001.",
  f"{WIKI}::exp__wildlife_biodiversity__serendib_scops_owl__001")
F(P, "Why do most adult male Sri Lankan elephants carry large tusks?",
  [["fewer than 10", "less than 10", "under 10", "10%", "10 percent", "minority", "few", "only a small"],
   ["tuskless", "makna", "maknas", "without tusks", "do not carry", "don't carry"]],
  ["most males carry large tusks because", "yes, most male elephants carry tusks"],
  "They do not. Fewer than 10% of wild male Sri Lankan elephants carry visible tusks; most males are tuskless 'maknas'.",
  f"{CKB}::HANDCRAFTED_QA[58] (Sri Lankan elephant)")

# ===========================================================================
# 9. PEOPLE, LANGUAGES & SOCIETY
# ===========================================================================
P = "people_languages_society"
C(P, "Roughly what percentage of Sri Lanka's population is Sinhalese?",
  [["75", "74", "three quarters", "three-quarters"]],
  "The Sinhalese make up about 75% of Sri Lanka's population, followed by Sri Lankan Tamils (~11%) and Moors (~9%).",
  f"{CKB}::HANDCRAFTED_QA[65] (Ethnic communities)", kw=["Sinhalese"])
C(P, "Which Muslim community forms about 9% of Sri Lanka's population?",
  [["Moors", "Sri Lankan Moors", "Moor"]],
  "Sri Lankan Moors (Muslims) make up about 9% of the population.",
  f"{CKB}::HANDCRAFTED_QA[65] (Ethnic communities)", kw=["9%"])
C(P, "In which city was the 1996 Cricket World Cup final played?",
  [["Lahore"]],
  "Sri Lanka beat Australia by 7 wickets in the 1996 final at the Gaddafi Stadium in Lahore on 17 March 1996.",
  f"{CKB}::V3_EXTRA_QA[81] (1996 Cricket World Cup)", kw=["1996"])
C(P, "Where did Sri Lanka beat India in the 1996 Cricket World Cup semi-final?",
  [["Kolkata", "Calcutta", "Eden Gardens"]],
  "Sri Lanka beat India in the 1996 semi-final in Kolkata before winning the final in Lahore.",
  f"{CKB}::HANDCRAFTED_QA[69] (1996 semi-final and final)", kw=["semi-final"])
C(P, "The 2014 ICC World Twenty20 final, which Sri Lanka won, was played in which city?",
  [["Dhaka", "Mirpur"]],
  "Sri Lanka won the 2014 ICC World Twenty20 final in Dhaka (Mirpur), beating India by 6 wickets.",
  f"{CKB}::V3_EXTRA_QA[80] (2014 World Twenty20)", kw=["2014"])
C(P, "Which Sri Lankan batter was Player of the Match in the 2014 World Twenty20 final?",
  [["Kumar Sangakkara", "Sangakkara"]],
  "Kumar Sangakkara was Player of the Match in the 2014 ICC World Twenty20 final in Dhaka.",
  f"{V5}::V5_ENTITY_CARDS[56] (1996 vs 2014)", kw=["2014"])
C(P, "What is Muttiah Muralitharan's career tally of One-Day International wickets?",
  [["534"]],
  "Muttiah Muralitharan took a world-record 534 ODI wickets, alongside 800 Test wickets.",
  f"{V5}::V5_ENTITY_CARDS[57] (Muttiah Muralitharan)", kw=["ODI"])
C(P, "What world-record Test partnership did Mahela Jayawardene and Kumar Sangakkara share?",
  [["624"]],
  "Mahela Jayawardene and Kumar Sangakkara shared a world-record 624-run Test partnership.",
  f"{CKB}::HANDCRAFTED_QA[67] (Mahela Jayawardene)", kw=["partnership"])
C(P, "Which wicketkeeper opened the batting with Sanath Jayasuriya at the 1996 World Cup?",
  [["Romesh Kaluwitharana", "Kaluwitharana"]],
  "Romesh Kaluwitharana opened with Sanath Jayasuriya at the 1996 World Cup, attacking the fielding-restriction overs.",
  f"{CKB}::HANDCRAFTED_QA[66] (Sanath Jayasuriya)", kw=["Jayasuriya"])
C(P, "What network of schools did C. W. W. Kannangara set up across the island to widen access to education?",
  [["Central Schools", "Central School", "Central College", "Madhya Maha Vidyalaya", "Madhya Vidyalaya"]],
  "Dr. C. W. W. Kannangara established island-wide Central Schools as part of the 1945 free education reforms.",
  f"{V5}::V5_GOLD_QA[171] (Father of Free Education)", kw=["Kannangara"])
C(P, "In which three scripts are Sri Lankan banknotes and road signs written?",
  [["Sinhala"], ["Tamil"], ["English"]],
  "Sri Lankan banknotes, street signs and government forms use three scripts: Sinhala, Tamil and English.",
  f"{V5}::V5_GOLD_QA[173] (Official scripts)")
C(P, "What is the name of the ancient Prakrit from which modern Sinhala and Dhivehi descend?",
  [["Elu", "Hela", "Helu", "Ela", "Hela Prakrit", "Helu Prakrit"]],
  "Elu (Hela or Helu Prakrit), a Middle Indo-Aryan Prakrit of the 3rd century BCE, was ancestral to Sinhala and Maldivian.",
  f"{WIKI}::exp__people_languages_society__elu__001", kw=["Prakrit"])
C(P, "Sri Lankan Creole Malay is still spoken especially in which southern district?",
  [["Hambantota"]],
  "Sri Lankan Creole Malay continues to be spoken in Hambantota District, traditionally home to many Sri Lankan Malays.",
  f"{WIKI}::exp__people_languages_society__sri_lanka_malay_language__001", kw=["Malay"])
C(P, "In which suburb of Kandy is Sri Lanka's largest university located?",
  [["Peradeniya"]],
  "The University of Peradeniya, Sri Lanka's largest university, is in Peradeniya, a suburb of Kandy.",
  f"{WIKI}::exp__people_languages_society__university_of_peradeniya__001", kw=["university"])
C(P, "At the end of which primary grade do Sri Lankan pupils sit the national Scholarship Examination?",
  [["5", "five", "fifth", "Grade 5"]],
  "Pupils sit the Grade 5 Scholarship Examination at the end of the fifth year of primary school.",
  f"{WIKI}::exp__people_languages_society__scholarship_examination__001", kw=["Scholarship Examination"])
C(P, "In which event did Duncan White win Olympic silver for Ceylon in 1948?",
  [["400m hurdles", "400 m hurdles", "400 metres hurdles", "400 meter hurdles", "400-metre hurdles", "hurdles"]],
  "Duncan White won silver in the men's 400 m hurdles at the 1948 London Olympics.",
  f"{CKB}::V3_EXTRA_QA[82] (Olympic medalists)", kw=["1948"])
C(P, "In which event did Susanthika Jayasinghe win Olympic silver at Sydney 2000?",
  [["200m", "200 m", "200 metres", "200 meters", "200-metre", "200"]],
  "Susanthika Jayasinghe won silver in the women's 200 m at the 2000 Sydney Olympics.",
  f"{CKB}::V3_EXTRA_QA[82] (Olympic medalists)", kw=["Sydney"])

F(P, "Why did Sri Lanka beat Pakistan in the final of the 2014 ICC World Twenty20?",
  [["India"], ["not Pakistan", "6 wickets", "six wickets", "actually", "didn't play Pakistan"]],
  ["beat pakistan in the final because", "yes, sri lanka beat pakistan"],
  "Sri Lanka did not beat Pakistan in that final. It beat India by 6 wickets in Dhaka to win the 2014 ICC World Twenty20.",
  f"{V5}::V5_ENTITY_CARDS[56] (1996 vs 2014)")
F(P, "Why did Sanath Jayasuriya score an unbeaten century in the 1996 World Cup final?",
  [["Aravinda de Silva", "Aravinda", "de Silva"], ["not Jayasuriya", "Player of the Tournament", "did not", "didn't", "actually", "107"]],
  ["jayasuriya scored an unbeaten century because", "yes, jayasuriya scored an unbeaten century"],
  "It was not Jayasuriya. Aravinda de Silva scored the unbeaten 107 in the 1996 final against Australia in Lahore; Jayasuriya was Player of the Tournament.",
  f"{CKB}::HANDCRAFTED_QA[69] (1996 final) + HANDCRAFTED_QA[66]")
F(P, "Why was the University of Peradeniya originally founded as the University of Colombo?",
  [["University of Ceylon"], ["1942", "not the University of Colombo", "actually", "rather"]],
  ["founded as the university of colombo because", "yes, it was founded as the university of colombo"],
  "It was not. The University of Peradeniya was originally established as the University of Ceylon in 1942.",
  f"{WIKI}::exp__people_languages_society__university_of_peradeniya__001")

# ===========================================================================
# 10. ECONOMY, GOVERNANCE & SYMBOLS
# ===========================================================================
P = "economy_governance_symbols"
C(P, "Which constitutional amendment of 1988 added the 29 national-list seats, bringing Parliament to 225 members?",
  [["Fourteenth", "14th"]],
  "The Fourteenth Amendment, passed on 24 May 1988, added 29 national-list seats and brought Parliament to 225 members.",
  f"{POL}::pol_cpt__002 (Constitutional amendments)", kw=["225"])
C(P, "Which amendment, certified in 2001, first created the Constitutional Council and independent commissions?",
  [["Seventeenth", "17th"]],
  "The Seventeenth Amendment (2001) created the Constitutional Council and independent commissions including an Election Commission.",
  f"{POL}::pol_cpt__002 + {CKB}::HANDCRAFTED_QA[73]", kw=["Constitutional Council"])
C(P, "Which 2010 amendment abolished the two-term limit on the presidency?",
  [["Eighteenth", "18th"]],
  "The Eighteenth Amendment (2010) removed the presidential two-term limit and repealed the Constitutional Council.",
  f"{POL}::pol_cpt__002 + {CKB}::HANDCRAFTED_QA[73]", kw=["two-term"])
C(P, "Which amendment of October 2022 barred dual citizens from contesting elections?",
  [["Twenty-First", "21st", "Twenty First"]],
  "The Twenty-First Amendment (October 2022) curbed presidential powers and barred dual citizens from contesting elections.",
  f"{POL}::pol_cpt__002 (Constitutional amendments)", kw=["dual citizens"])
C(P, "On what date did Sri Lanka's present (1978) Constitution come into effect?",
  [["7 September 1978", "September 7, 1978", "7th September 1978", "September 7 1978", "7 September", "September 7"]],
  "The 1978 Constitution came into effect on 7 September 1978, keeping the executive presidency and creating a single-chamber Parliament.",
  f"{POL}::pol_cpt__001 (Independence and constitutions)", kw=["1978"])
C(P, "Into how many cents is the Sri Lankan rupee divided?",
  [["100", "hundred", "one hundred"]],
  "The Sri Lankan rupee (LKR) is subdivided into 100 cents.",
  f"{CKB}::HANDCRAFTED_QA[74] (Currency)", kw=["cents"])
C(P, "What kind of sword does the golden lion hold on Sri Lanka's national flag?",
  [["kastane", "kastana", "kasthane"]],
  "The golden lion on the Lion Flag holds a kastane sword.",
  f"{POL}::ref_cpt__013 (National Symbols)", kw=["lion"])
C(P, "Sri Lanka's constitution gives the country what full formal name?",
  [["Democratic Socialist Republic of Sri Lanka", "Democratic Socialist Republic"]],
  "Sri Lanka's official name is the Democratic Socialist Republic of Sri Lanka.",
  f"{POL}::ref_cpt__013 (National Symbols)", kw=["Republic"])
C(P, "The United National Party was established on 6 September 1946 by which leader?",
  [["D. S. Senanayake", "DS Senanayake", "D.S. Senanayake", "Don Stephen Senanayake"]],
  "D. S. Senanayake founded the United National Party on 6 September 1946.",
  f"{POL}::pol_cpt__008 (Major parties)", forbidden=["dudley senanayake founded"], kw=["UNP"])
C(P, "Who founded the Janatha Vimukthi Peramuna in 1965?",
  [["Rohana Wijeweera", "Wijeweera"]],
  "The JVP was founded on 14 May 1965 by Rohana Wijeweera, who led it until 1989.",
  f"{POL}::pol_cpt__009 (Left parties and alliances)", kw=["JVP"])
C(P, "Which leader founded the Ilankai Tamil Arasu Kachchi (Federal Party) in 1949?",
  [["Chelvanayakam", "S. J. V. Chelvanayakam", "SJV Chelvanayakam", "Chelva"]],
  "The ITAK (Federal Party) was founded on 18 December 1949 by S. J. V. Chelvanayakam, with C. Vanniasingam and E. M. V. Naganathan.",
  f"{POL}::pol_cpt__010 (Minority parties)", kw=["ITAK"])
C(P, "Who founded the Sri Lanka Muslim Congress at Kattankudy in 1981?",
  [["Ashraff", "M. H. M. Ashraff", "Ashraf", "MHM Ashraff"]],
  "The Sri Lanka Muslim Congress was founded in 1981 at Kattankudy by M. H. M. Ashraff; it is led by Rauff Hakeem.",
  f"{POL}::pol_cpt__010 (Minority parties)", kw=["SLMC"])
C(P, "What share of the national vote did the National People's Power win in the November 2024 parliamentary election?",
  [["61.56", "61.5", "61.6", "62", "61"]],
  "On 14 November 2024 the NPP won 61.56% of the vote and 159 of 225 seats, topping 21 of 22 districts.",
  f"{POL}::pol_cpt__013 (Parliamentary elections)", kw=["159"])
C(P, "Up to how many candidates may a voter rank on a Sri Lankan presidential ballot?",
  [["3", "three"]],
  "Voters may rank up to three candidates; if no one wins a majority, later preferences of eliminated ballots go to the top two.",
  f"{POL}::pol_cpt__011 (The electoral system)", kw=["preferences"])
C(P, "What share of bondholders took part in Sri Lanka's December 2024 international sovereign bond exchange?",
  [["98"]],
  "Sri Lanka completed its international sovereign bond exchange in December 2024 with 98% bondholder participation.",
  f"{CKB}::HANDCRAFTED_QA[18] (Sovereign bonds, December 2024)", kw=["bondholders"])
C(P, "To which income category did the World Bank move Sri Lanka in July 2026?",
  [["upper-middle", "upper middle"]],
  "In July 2026 the World Bank reclassified Sri Lanka from lower-middle-income to upper-middle-income.",
  f"{CKB}::HANDCRAFTED_QA[19] (World Bank classification, July 2026)", kw=["World Bank"])
C(P, "Counting from J. R. Jayewardene, which number executive President of Sri Lanka is Anura Kumara Dissanayake?",
  [["ninth", "9th", "9"]],
  "Anura Kumara Dissanayake, elected in September 2024, is the ninth executive President of Sri Lanka.",
  f"{POL}::pol_cpt__006 (Presidents, 2005 to 2026)", kw=["executive President"])

F(P, "Why did the Senate of Ceylon keep sitting after the 1972 Republican Constitution came into force?",
  [["abolished"], ["1971", "before 1972", "did not", "didn't", "actually"]],
  ["the senate kept sitting because", "yes, the senate continued after 1972"],
  "It did not. The Senate of Ceylon was abolished on 2 October 1971, before the Republican Constitution of 22 May 1972 created a single National State Assembly.",
  f"{WIKI}::exp__economy_governance_symbols__senate_of_ceylon__001")
F(P, "Why did the IMF approve a US$10 billion bailout for Sri Lanka in March 2023?",
  [["3 billion", "three billion", "2.9 billion", "$3 billion"], ["not 10 billion", "Extended Fund Facility", "EFF", "48-month", "48 month", "actually"]],
  ["approved a us$10 billion bailout because", "yes, the imf approved us$10 billion"],
  "The IMF did not approve US$10 billion. On 20 March 2023 it approved a 48-month Extended Fund Facility of about US$3 billion.",
  f"{POL}::pol_cpt__019 (The 2022 economic crisis and recovery)")
F(P, "Why did Sajith Premadasa found the Sri Lanka Freedom Party in 1951?",
  [["Bandaranaike", "S. W. R. D."], ["Samagi Jana Balawegaya", "SJB", "2020", "not Sajith", "did not found", "didn't found", "actually"]],
  ["sajith premadasa founded the slfp because", "yes, sajith premadasa founded the sri lanka freedom party"],
  "He did not. The SLFP was founded on 2 September 1951 by S. W. R. D. Bandaranaike; Sajith Premadasa founded the Samagi Jana Balawegaya in 2020.",
  f"{POL}::pol_cpt__008 (Major parties)")


# ===========================================================================
# Leak guard
# ===========================================================================
# Same stopwords and normalisation as scripts/build_master_sft.py (norm / content_tokens).
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do", "does",
    "for", "from", "give", "how", "i", "in", "is", "it", "its", "lanka", "lankan",
    "lankans", "lankas", "me", "name", "of", "on", "or", "sri", "tell", "that",
    "the", "their", "them", "there", "these", "this", "to", "was", "were", "what",
    "whats", "when", "where", "which", "who", "why", "with", "you", "your",
    "about", "explain", "describe", "overview", "concise", "briefly", "main",
}


def norm(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def content_tokens(text: str) -> Set[str]:
    return {t for t in norm(text).split() if len(t) >= 2 and t not in STOPWORDS}


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_jsonl(path: Path) -> List[dict]:
    rows = []
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def question_lines(text: str) -> List[str]:
    """Question-like lines in a CPT doc: segments ending in '?'."""
    out = []
    for line in text.splitlines():
        for seg in re.findall(r"[^.!?\n]*\?", line):
            seg = re.sub(r"^\s*(?:Q\s*[:.]|Question\s*[:.]|[-*#\d.)\s]+)", "", seg).strip()
            if len(seg.split()) >= 3:
                out.append(seg)
    return out


def collect_guard() -> List[Tuple[str, str]]:
    guard: List[Tuple[str, str]] = []
    for path in (EVAL_V1_PATH, EVAL_V2_PATH, DEV_QA_PATH):
        for r in load_jsonl(path):
            if r.get("question"):
                guard.append((path.name, r["question"]))
    for path in sorted(glob.glob(str(ROOT / "data" / "sft" / "*.jsonl"))):
        name = Path(path).name
        for r in load_jsonl(Path(path)):
            if r.get("question"):
                guard.append((name, r["question"]))
            if r.get("prompt"):
                guard.append((name, r["prompt"]))
            for m in r.get("messages", []):
                if m.get("role") == "user" and m.get("content"):
                    guard.append((name, m["content"]))
    for path in sorted(glob.glob(str(ROOT / "data" / "cpt" / "*.jsonl"))):
        name = Path(path).name
        for r in load_jsonl(Path(path)):
            for q in question_lines(r.get("text", "")):
                guard.append((name, q))
    # Questions in the Python knowledge banks (the SFT builders draw on these).
    try:
        import curated_knowledge_bank as ckb
        for t in list(ckb.CURATED_QA_BANK) + list(ckb.HANDCRAFTED_QA) + list(ckb.V3_EXTRA_QA):
            guard.append(("curated_knowledge_bank.py", t[0]))
        for t in list(ckb.CURATED_DPO_SWAPS) + list(getattr(ckb, "V3_EXTRA_DPO_SWAPS", [])):
            guard.append(("curated_knowledge_bank.py", t[0]))
    except Exception as exc:  # pragma: no cover
        print(f"WARNING: could not load curated_knowledge_bank: {exc}")
    try:
        import v5_knowledge_expansion as v5
        for t in v5.V5_GOLD_QA:
            guard.append(("v5_knowledge_expansion.py", t[0]))
        for t in v5.V5_PRESUPPOSITION_DPO:
            guard.append(("v5_knowledge_expansion.py", t[0]))
        for r in v5.V5_DEV_QA_80:
            guard.append(("v5_knowledge_expansion.py", r["question"]))
    except Exception as exc:  # pragma: no cover
        print(f"WARNING: could not load v5_knowledge_expansion: {exc}")
    return guard


def leak_check(items: List[dict]) -> Tuple[List[dict], Counter, List[Tuple[float, str, str, str]]]:
    guard = collect_guard()
    prepared = []
    seen = set()
    for src, q in guard:
        n = norm(q)
        if not n or (src, n) in seen:
            continue
        seen.add((src, n))
        prepared.append((src, q, n, content_tokens(q)))
    per_source = Counter(src for src, *_ in prepared)

    hits: List[dict] = []
    closest: List[Tuple[float, str, str, str]] = []
    for it in items:
        q = it["question"]
        nq, tq = norm(q), content_tokens(q)
        best = (0.0, "", "")
        for src, raw, n, toks in prepared:
            j = jaccard(tq, toks)
            if j > best[0]:
                best = (j, src, raw)
            reason = None
            if nq == n:
                reason = "exact"
            elif j > 0.8:
                reason = f"jaccard={j:.2f}"
            elif j > 0.45:
                r = difflib.SequenceMatcher(None, nq, n).ratio()
                if r > 0.8:
                    reason = f"jaccard={j:.2f}+difflib={r:.2f}"
            if reason:
                hits.append({"id": it["id"], "question": q, "source": src, "match": raw, "reason": reason})
        closest.append((best[0], it["id"], best[1], best[2]))
    # Within-v3 duplicates
    for i, a in enumerate(items):
        for b in items[i + 1:]:
            j = jaccard(content_tokens(a["question"]), content_tokens(b["question"]))
            if norm(a["question"]) == norm(b["question"]) or j > 0.8:
                hits.append({"id": a["id"], "question": a["question"], "source": "eval_v3 (self)",
                             "match": b["question"], "reason": f"jaccard={j:.2f}"})
    closest.sort(reverse=True)
    return hits, per_source, closest


# ===========================================================================
# Schema validation
# ===========================================================================
SCHEMA_KEYS = ["id", "pillar", "category", "question", "expected_keywords", "required_concepts",
               "forbidden_concepts", "check_negation", "reference_answer", "source_ref"]


def schema_errors(items: List[dict]) -> List[str]:
    errs = []
    ids = set()
    for it in items:
        rid = it.get("id", "?")
        if list(it.keys()) != SCHEMA_KEYS:
            errs.append(f"{rid}: keys {list(it.keys())}")
        if rid in ids:
            errs.append(f"{rid}: duplicate id")
        ids.add(rid)
        if it["pillar"] not in PILLARS:
            errs.append(f"{rid}: bad pillar {it['pillar']}")
        if it["category"] not in ("core_factual", "false_premise"):
            errs.append(f"{rid}: bad category")
        if not re.fullmatch(rf"eval_v3__{it['category']}__\d{{3}}", rid):
            errs.append(f"{rid}: bad id format")
        if len(it["question"].split()) < 3 or not it["question"].strip().endswith("?"):
            errs.append(f"{rid}: question must be 3+ words ending in '?'")
        if len(it["reference_answer"].split()) < 6:
            errs.append(f"{rid}: reference_answer too short")
        kws = it["expected_keywords"]
        if not isinstance(kws, list) or len(kws) < 2 or not all(isinstance(k, str) and k.strip() for k in kws):
            errs.append(f"{rid}: expected_keywords needs 2+ strings")
        rc = it["required_concepts"]
        if not rc or not all(isinstance(g, list) and g and all(isinstance(a, str) and a.strip() for a in g) for g in rc):
            errs.append(f"{rid}: required_concepts must be non-empty alias groups")
        if not isinstance(it["forbidden_concepts"], list):
            errs.append(f"{rid}: forbidden_concepts must be a list")
        if it["category"] == "false_premise":
            if len(rc) < 2:
                errs.append(f"{rid}: false_premise needs rebuttal + fact groups")
            if not it["forbidden_concepts"]:
                errs.append(f"{rid}: false_premise needs forbidden claims")
            if it["check_negation"]:
                errs.append(f"{rid}: false_premise must have check_negation false")
        elif not it["check_negation"] and " NOT " not in it["question"]:
            errs.append(f"{rid}: core_factual must have check_negation true (except 'which is NOT' items)")
        if not isinstance(it["source_ref"], str) or "::" not in it["source_ref"]:
            errs.append(f"{rid}: source_ref must be '<file>::<entry>'")
    return errs


def assign_ids(items: List[dict]) -> List[dict]:
    counters: Counter = Counter()
    out = []
    for it in items:
        counters[it["category"]] += 1
        row = {"id": f"eval_v3__{it['category']}__{counters[it['category']]:03d}"}
        row.update(it)
        out.append({k: row[k] for k in SCHEMA_KEYS})
    return out


def main() -> int:
    # Core items first, then false premises, each in pillar order.
    ordered = [i for p in PILLARS for i in ITEMS if i["pillar"] == p and i["category"] == "core_factual"]
    ordered += [i for p in PILLARS for i in ITEMS if i["pillar"] == p and i["category"] == "false_premise"]
    items = assign_ids(ordered)

    ok = True
    counts = Counter((it["pillar"], it["category"]) for it in items)
    print("=" * 78)
    print(f"Eval v3 items: {len(items)}")
    print(f"{'pillar':<30}{'core_factual':>14}{'false_premise':>15}{'total':>8}")
    for p in PILLARS:
        c, f = counts[(p, "core_factual")], counts[(p, "false_premise")]
        flag = "" if (c, f) == (CORE_PER_PILLAR, FP_PER_PILLAR) else "  <-- WRONG"
        ok &= not flag
        print(f"{p:<30}{c:>14}{f:>15}{c + f:>8}{flag}")
    cat = Counter(it["category"] for it in items)
    print(f"{'TOTAL':<30}{cat['core_factual']:>14}{cat['false_premise']:>15}{len(items):>8}")
    if len(items) != 200:
        ok = False
        print("ERROR: expected exactly 200 items")

    errs = schema_errors(items)
    try:
        import validate_dataset as vd
        vd_errs, _, _, _ = vd.validate_eval_file(OUT_PATH, items, is_v2=True)
        errs += [f"validate_dataset: {e}" for e in vd_errs]
        print("validate_dataset.validate_eval_file(is_v2=True): " + ("PASS" if not vd_errs else f"{len(vd_errs)} error(s)"))
    except Exception as exc:
        print(f"validate_dataset.validate_eval_file unavailable ({exc}); JSON-schema check only")
    print("Schema check: " + ("PASS" if not errs else f"{len(errs)} error(s)"))
    for e in errs:
        print("  -", e)
    ok &= not errs

    hits, per_source, closest = leak_check(items)
    print("-" * 78)
    print("Leak guard (exact | Jaccard > 0.8 | Jaccard > 0.45 and difflib > 0.8)")
    print(f"Guard prompts compared: {sum(per_source.values()):,}")
    for src, n in sorted(per_source.items()):
        print(f"  {src:<40}{n:>7,}")
    print(f"LEAK HITS: {len(hits)}")
    for h in hits:
        print(f"  [{h['reason']}] {h['id']}: {h['question']!r}\n      ~ ({h['source']}) {h['match']!r}")
    info65 = sum(1 for j, *_ in closest if j >= 0.65)
    print(f"(info) items with a guard prompt at Jaccard >= 0.65 (build_master_sft threshold): {info65}")
    print("(info) 5 closest guard prompts by Jaccard:")
    for j, rid, src, raw in closest[:5]:
        print(f"  {j:.2f} {rid} ~ ({src}) {raw[:90]!r}")
    ok &= not hits

    if not ok:
        print("FAILED: file not written.")
        return 1
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"Wrote {len(items)} items -> {OUT_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
