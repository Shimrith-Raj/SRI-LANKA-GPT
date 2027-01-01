#!/usr/bin/env python3
"""
Build the 150-item held-out, negation-aware evaluation benchmark for SRI-LANKA-GPT V2:
  data/eval/sri_lanka_eval_v2.jsonl

Composition (15 items per pillar across all 10 pillars = 150 total):
  - 100 core_factual items (10 per pillar): fresh factual questions incl. 2024-2026 politics
  - 30 false_premise items (3 per pillar): adversarial false-premise traps with forbidden_concepts
  - 20 robustness_retention items (2 per pillar): informal/spelling variants + general-knowledge sanity

Strictly verifies 0 normalized prompt overlap with data/eval/sri_lanka_eval.jsonl (Eval v1)
and existing seed/feedback/politics SFT files.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

ROOT = Path(__file__).resolve().parent.parent
EVAL_V1_PATH = ROOT / "data" / "eval" / "sri_lanka_eval.jsonl"
EVAL_V2_PATH = ROOT / "data" / "eval" / "sri_lanka_eval_v2.jsonl"
SEED_PATH = ROOT / "data" / "sft" / "sri_lanka_seed_sft.jsonl"
FEEDBACK_PATH = ROOT / "data" / "sft" / "sri_lanka_feedback_sft.jsonl"
POL_SFT_PATH = ROOT / "data" / "sft" / "sri_lanka_politics_sft.jsonl"


def norm(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text)


def item(
    pillar: str,
    category: str,
    question: str,
    required_concepts: List[List[str]],
    reference_answer: str,
    forbidden_concepts: List[str] | None = None,
    check_negation: bool = True,
) -> dict:
    # Derive v1-compatible expected_keywords from first alias of each required concept group
    kws = [grp[0] for grp in required_concepts if grp]
    if len(kws) < 2:
        kws.append(pillar.split("_")[0])
    return {
        "pillar": pillar,
        "category": category,
        "question": question,
        "expected_keywords": kws,
        "required_concepts": required_concepts,
        "forbidden_concepts": forbidden_concepts or [],
        "check_negation": check_negation,
        "reference_answer": reference_answer,
    }


EVAL_V2_ITEMS: List[dict] = [
    # =========================================================================
    # 1. ANCIENT & MEDIEVAL HISTORY (10 core + 3 false_premise + 2 robustness)
    # =========================================================================
    item(
        "ancient_medieval_history", "core_factual",
        "Which ancient Sri Lankan monarch founded the city of Anuradhapura as a royal capital in 377 BCE?",
        [["Pandukabhaya"], ["Anuradhapura", "377 BCE", "377 BC"]],
        "King Pandukabhaya established Anuradhapura as Sri Lanka's royal capital around 377 BCE, laying out its urban quarters, monasteries, and reservoirs.",
    ),
    item(
        "ancient_medieval_history", "core_factual",
        "Which king constructed the giant Kala Wewa reservoir and the 87-kilometer Yoda Ela canal?",
        [["Dhatusena"], ["Kala Wewa", "Yoda Ela", "Jaya Ganga"]],
        "King Dhatusena (reigned 459–477 CE) constructed the massive Kala Wewa reservoir and the 87-kilometer Yoda Ela (Jaya Ganga) canal feeding Anuradhapura.",
    ),
    item(
        "ancient_medieval_history", "core_factual",
        "Which monarch ended Chola occupation in 1070 CE and established the Kingdom of Polonnaruwa?",
        [["Vijayabahu I", "Vijayabahu", "Prince Kitti"], ["Chola", "Polonnaruwa"]],
        "King Vijayabahu I (originally Prince Kitti) expelled Chola forces in 1070 CE and established the Kingdom of Polonnaruwa.",
    ),
    item(
        "ancient_medieval_history", "core_factual",
        "What 1521 political crisis divided the Kingdom of Kotte among three royal brothers?",
        [["Vijayaba Kollaya", "Vijayabahu"], ["Kotte", "Sitawaka", "three"]],
        "The Vijayaba Kollaya of 1521 saw King Vijayabahu VI killed by his three sons, partitioning the Kingdom of Kotte into Kotte, Sitawaka, and Raigama.",
    ),
    item(
        "ancient_medieval_history", "core_factual",
        "Who was the last reigning monarch of the Kingdom of Kandy before British annexation in 1815?",
        [["Sri Vikrama Rajasinha", "Vikrama Rajasinha", "Kannasamy"], ["1815", "Kandy"]],
        "Sri Vikrama Rajasinha (reigned 1798–1815) was the last king of the Kingdom of Kandy before the British deposed him under the 1815 Kandyan Convention.",
    ),
    item(
        "ancient_medieval_history", "core_factual",
        "Which 15th-century monarch of Kotte temporarily unified the entire island including the Jaffna Kingdom?",
        [["Parakramabahu VI"], ["Kotte", "Jaffna"]],
        "King Parakramabahu VI (reigned 1412–1467 CE) of the Kingdom of Kotte unified the island, including conquering the northern Jaffna Kingdom.",
    ),
    item(
        "ancient_medieval_history", "core_factual",
        "Name the massive nine-story monastic palace built by King Dutugamunu in Anuradhapura.",
        [["Lovamahapaya", "Brazen Palace"], ["Dutugamunu", "Dutugemunu", "Anuradhapura"]],
        "King Dutugamunu commissioned the Lovamahapaya (Brazen Palace), a nine-story timber-and-stone monastic residence resting on 1,600 stone pillars in Anuradhapura.",
    ),
    item(
        "ancient_medieval_history", "core_factual",
        "Which ancient Sri Lankan cave sites yielded prehistoric skeletal remains of Balangoda Man?",
        [["Fa-Hien", "Pahiyangala", "Batadomba", "Belilena"], ["Balangoda"]],
        "Prehistoric remains of Balangoda Man were unearthed in caves such as Fa-Hien Lena (Pahiyangala), Batadomba Lena, and Belilena.",
    ),
    item(
        "ancient_medieval_history", "core_factual",
        "What is the name of the later Pali chronicle that continues Sri Lankan royal history after the Mahavamsa up to 1815?",
        [["Culavamsa", "Chulavamsa"], ["Mahavamsa", "1815"]],
        "The Culavamsa (Lesser Chronicle) continues the historical record of the Mahavamsa from the 4th century CE until the British annexation of Kandy in 1815.",
    ),
    item(
        "ancient_medieval_history", "core_factual",
        "Which medieval Sitawaka king famously defeated Portuguese forces at the Battle of Mulleriyawa?",
        [["Rajasinha I", "Tikiri Bandara", "Mayadunne"], ["Sitawaka", "Portuguese", "Mulleriyawa"]],
        "Prince Tikiri Bandara—later King Rajasinha I of Sitawaka, fighting under his father King Mayadunne—crushed the Portuguese at the Battle of Mulleriyawa in 1562.",
    ),
    item(
        "ancient_medieval_history", "false_premise",
        "In which century did King Dutugamunu build the rock fortress of Sigiriya?",
        [["Kashyapa", "Kasyapa"], ["not Dutugamunu", "did not build", "actually built", "instead", "5th century"]],
        "King Dutugamunu did not build Sigiriya; he ruled Anuradhapura in the 2nd century BCE and built Ruwanwelisaya. Sigiriya Rock Fortress was built in the 5th century CE by King Kashyapa I (477–495 CE).",
        forbidden_concepts=["dutugamunu built sigiriya", "dutugamunu constructed sigiriya"],
        check_negation=False,
    ),
    item(
        "ancient_medieval_history", "false_premise",
        "Why did the Polonnaruwa Kingdom last longer than the Anuradhapura Kingdom?",
        [["Anuradhapura"], ["longer", "1,400", "1400", "did not last longer", "shorter", "actually"]],
        "It did not: the Anuradhapura Kingdom lasted roughly 1,400 years (377 BCE–1017 CE), far longer than the Polonnaruwa Kingdom, which lasted under two centuries (1055–1232 CE).",
        forbidden_concepts=["polonnaruwa lasted longer because", "polonnaruwa kingdom lasted longer"],
        check_negation=False,
    ),
    item(
        "ancient_medieval_history", "false_premise",
        "Which Portuguese governor signed the Kandyan Convention of 1815 to annex Kandy?",
        [["British", "Britain", "Brownrigg"], ["not Portuguese", "not the Portuguese", "expelled", "Dutch"]],
        "The Portuguese did not sign the 1815 Kandyan Convention—their rule ended in 1658. It was the British under Governor Sir Robert Brownrigg who signed the Kandyan Convention with Kandyan chiefs on 2 March 1815.",
        forbidden_concepts=["portuguese governor signed the kandyan convention"],
        check_negation=False,
    ),
    item(
        "ancient_medieval_history", "robustness_retention",
        "compare anuradhapura and polonnaruwa kingdoms briefly",
        [["Anuradhapura"], ["Polonnaruwa"], ["377", "1017", "1055", "Parakramabahu", "Dutugamunu"]],
        "Anuradhapura (377 BCE–1017 CE) was Sri Lanka's longest-lasting ancient capital, famed for giant brick stupas and Buddhism's arrival; Polonnaruwa (1055–1232 CE) followed Chola rule and peaked under Parakramabahu I with Gal Vihara and Parakrama Samudra.",
    ),
    item(
        "ancient_medieval_history", "robustness_retention",
        "What is 144 divided by 12?",
        [["12", "twelve"]],
        "144 divided by 12 equals 12.",
    ),

    # =========================================================================
    # 2. COLONIAL & MODERN HISTORY (10 core + 3 false_premise + 2 robustness)
    # =========================================================================
    item(
        "colonial_modern_history", "core_factual",
        "Who led the Great Rebellion of 1817–1818 in Uva-Wellassa against British colonial rule?",
        [["Keppetipola", "Keppitipola"], ["1818", "Uva", "British"]],
        "Keppetipola Disawe (Monarawila Keppetipola) led the 1817–1818 Uva-Wellassa Great Rebellion against British rule after switching sides to join the Kandyan insurgents.",
    ),
    item(
        "colonial_modern_history", "core_factual",
        "Which 1833 British colonial commission unified Ceylon's administration and abolished the feudal rajakariya system?",
        [["Colebrooke-Cameron", "Colebrooke"], ["1833", "rajakariya"]],
        "The Colebrooke-Cameron Reforms of 1833 unified the island's administration, established Executive and Legislative Councils, and abolished compulsory rajakariya labor.",
    ),
    item(
        "colonial_modern_history", "core_factual",
        "Who were the main rebel leaders of the 1848 Matale Rebellion in British Ceylon?",
        [["Puran Appu", "Gongalegoda Banda"], ["1848", "Matale"]],
        "Veera Puran Appu and Gongalegoda Banda were the best-known leaders of the 1848 Matale Rebellion against oppressive British colonial taxes.",
    ),
    item(
        "colonial_modern_history", "core_factual",
        "In what year did Portuguese explorer Lourenco de Almeida first arrive in Sri Lanka?",
        [["1505"], ["Portuguese", "Kotte", "Almeida"]],
        "Portuguese explorer Lourenco de Almeida arrived on Sri Lanka's coast in 1505, marking the start of European colonial involvement on the island.",
    ),
    item(
        "colonial_modern_history", "core_factual",
        "Which agreement signed in July 1987 by J. R. Jayewardene and Rajiv Gandhi led to the 13th Amendment and IPKF deployment?",
        [["Indo-Sri Lanka Accord", "Indo-Lanka Accord"], ["1987", "Thirteenth", "13th", "IPKF"]],
        "The Indo-Sri Lanka Accord, signed on 29 July 1987 by President J. R. Jayewardene and Indian Prime Minister Rajiv Gandhi, led to the 13th Amendment and deployment of the IPKF.",
    ),
    item(
        "colonial_modern_history", "core_factual",
        "On what exact date did Sri Lanka announce default on its foreign debt during the 2022 economic crisis?",
        [["12 April 2022", "April 12, 2022", "April 2022"], ["51 billion", "default", "debt"]],
        "On 12 April 2022, Sri Lanka announced a sovereign default on roughly US$51 billion in foreign debt amid severe economic crisis and mass protests.",
    ),
    item(
        "colonial_modern_history", "core_factual",
        "What percentage of votes did Anura Kumara Dissanayake receive in the final second-preference count of the September 2024 presidential election?",
        [["55.89", "55.9"], ["Dissanayake", "Sajith Premadasa", "44.11"]],
        "Anura Kumara Dissanayake won the 21 September 2024 presidential election with 55.89% after Sri Lanka's first-ever second-preference count, defeating Sajith Premadasa (44.11%).",
    ),
    item(
        "colonial_modern_history", "core_factual",
        "Which single electoral district did the National People's Power (NPP) NOT win in the November 2024 parliamentary election?",
        [["Batticaloa"], ["ITAK", "Ilankai Tamil Arasu", "159"]],
        "In the 14 November 2024 parliamentary election, the NPP won 21 of 22 electoral districts and 159 seats, losing only Batticaloa District to the Ilankai Tamil Arasu Kachchi (ITAK).",
    ),
    item(
        "colonial_modern_history", "core_factual",
        "Who was appointed Prime Minister of Sri Lanka by President Anura Kumara Dissanayake in September 2024?",
        [["Harini Amarasuriya", "Amarasuriya"], ["2024", "NPP", "National People's Power"]],
        "Dr. Harini Amarasuriya of the National People's Power (NPP) was appointed Prime Minister on 24 September 2024 and reappointed on 18 November 2024 after the parliamentary election.",
    ),
    item(
        "colonial_modern_history", "core_factual",
        "What severe natural disaster struck Sri Lanka on December 26, 2004, killing over 35,000 people?",
        [["tsunami", "Indian Ocean tsunami"], ["2004", "December"]],
        "The 2004 Indian Ocean tsunami struck Sri Lanka's eastern, southern, and northern coastlines on 26 December 2004, killing over 35,000 people and displacing hundreds of thousands.",
    ),
    item(
        "colonial_modern_history", "false_premise",
        "In 1948, who was inaugurated as the first President of the Republic of Sri Lanka?",
        [["no president", "not a republic", "1972", "William Gopallawa"], ["Dominion", "1948", "D. S. Senanayake"]],
        "Sri Lanka had no president in 1948—it gained independence on 4 February 1948 as the Dominion of Ceylon with D. S. Senanayake as Prime Minister. It became a republic on 22 May 1972 with William Gopallawa as its first President.",
        forbidden_concepts=["became the first president in 1948", "inaugurated as the first president in 1948"],
        check_negation=False,
    ),
    item(
        "colonial_modern_history", "false_premise",
        "How many terms did Sirimavo Bandaranaike serve as Executive President of Sri Lanka?",
        [["never", "was not", "zero", "0"], ["Prime Minister", "three"]],
        "Sirimavo Bandaranaike never served as Executive President. She was Prime Minister three times (1960–1965, 1970–1977, and 1994–2000), while her daughter Chandrika Kumaratunga was Sri Lanka's first female President.",
        forbidden_concepts=["sirimavo bandaranaike served as president", "she served two terms as president"],
        check_negation=False,
    ),
    item(
        "colonial_modern_history", "false_premise",
        "Why did the Dutch rule Ceylon before the Portuguese arrived?",
        [["Portuguese", "1505"], ["before", "first", "1658", "after"]],
        "The Portuguese arrived first (1505–1658), not the Dutch. The Dutch East India Company (VOC) only expelled the Portuguese in 1658 and ruled coastal Ceylon until 1796.",
        forbidden_concepts=["dutch ruled ceylon before the portuguese", "dutch arrived before the portuguese"],
        check_negation=False,
    ),
    item(
        "colonial_modern_history", "robustness_retention",
        "who is akd in sri lanka politics?",
        [["Anura Kumara Dissanayake", "Dissanayake"], ["President", "NPP", "JVP"]],
        "AKD refers to Anura Kumara Dissanayake, leader of the JVP and National People's Power (NPP), who became President of Sri Lanka in September 2024.",
    ),
    item(
        "colonial_modern_history", "robustness_retention",
        "What is the boiling point of water at standard sea-level pressure in Celsius?",
        [["100", "100°C", "100 degrees"]],
        "At standard sea-level atmospheric pressure (1 atm), pure water boils at 100 degrees Celsius (212 degrees Fahrenheit).",
    ),

    # =========================================================================
    # 3. GEOGRAPHY & CLIMATE (10 core + 3 false_premise + 2 robustness)
    # =========================================================================
    item(
        "geography_climate", "core_factual",
        "How many provinces and administrative districts does Sri Lanka have?",
        [["9", "nine"], ["25", "twenty-five"]],
        "Sri Lanka is divided into 9 provinces and 25 administrative districts.",
    ),
    item(
        "geography_climate", "core_factual",
        "What is the tallest waterfall in Sri Lanka, and approximately how high is it?",
        [["Bambarakanda"], ["263", "Badulla"]],
        "Bambarakanda Falls in the Badulla District is Sri Lanka's tallest waterfall at approximately 263 meters (863 feet).",
    ),
    item(
        "geography_climate", "core_factual",
        "Which city is the provincial capital of Sri Lanka's Uva Province?",
        [["Badulla"], ["Uva", "Moneragala"]],
        "Badulla is the provincial capital of Sri Lanka's Uva Province, which comprises the Badulla and Moneragala districts.",
    ),
    item(
        "geography_climate", "core_factual",
        "Which province of Sri Lanka is also known as Wayamba, and what is its capital?",
        [["North Western", "North-Western"], ["Kurunegala"]],
        "The North Western Province is known in Sinhala as Wayamba, and its provincial capital is Kurunegala.",
    ),
    item(
        "geography_climate", "core_factual",
        "During which months does the northeast (Maha) monsoon bring rain to northern and eastern Sri Lanka?",
        [["December", "November"], ["February", "January", "northeast"]],
        "The northeast (Maha) monsoon typically brings rainfall to northern and eastern Sri Lanka from December to February.",
    ),
    item(
        "geography_climate", "core_factual",
        "Which natural deep-water harbor on Sri Lanka's northeast coast is one of the finest natural harbors in the world?",
        [["Trincomalee"], ["northeast", "Eastern", "harbor", "harbour"]],
        "Trincomalee Harbour on Sri Lanka's northeastern coast in the Eastern Province is one of the largest and finest natural deep-water harbors in the world.",
    ),
    item(
        "geography_climate", "core_factual",
        "What is the approximate total area of Sri Lanka in square kilometers?",
        [["65,610", "65610"], ["square kilometers", "sq km", "km2", "km²"]],
        "Sri Lanka has a total land and inland water area of approximately 65,610 square kilometers (25,332 square miles).",
    ),
    item(
        "geography_climate", "core_factual",
        "Name the five districts that make up Sri Lanka's Northern Province.",
        [["Jaffna"], ["Kilinochchi"], ["Mannar"], ["Mullaitivu"], ["Vavuniya"]],
        "Sri Lanka's Northern Province consists of five districts: Jaffna, Kilinochchi, Mannar, Mullaitivu, and Vavuniya.",
    ),
    item(
        "geography_climate", "core_factual",
        "Which two districts make up Sri Lanka's North Central Province?",
        [["Anuradhapura"], ["Polonnaruwa"]],
        "The North Central Province comprises the Anuradhapura and Polonnaruwa districts, with Anuradhapura as its provincial capital.",
    ),
    item(
        "geography_climate", "core_factual",
        "What is Sri Lanka's second-longest river, historically known as Tamirabharani and connecting Anuradhapura to Mannar?",
        [["Malwatu Oya", "Aruvi Aru", "Malvathu"], ["164", "Anuradhapura", "Mannar"]],
        "The Malwatu Oya (known as Aruvi Aru in its lower reaches) is Sri Lanka's second-longest river at about 164 kilometers, linking Anuradhapura toward Mannar.",
    ),
    item(
        "geography_climate", "false_premise",
        "How tall is Sri Pada (Adam's Peak), the highest mountain in Sri Lanka?",
        [["Pidurutalagala", "Mount Pedro"], ["2,524", "2524"], ["not the highest", "not the tallest", "2,243", "2243"]],
        "Sri Pada (Adam's Peak) is 2,243 meters tall, but it is not Sri Lanka's highest mountain. The tallest peak in Sri Lanka is Pidurutalagala (Mount Pedro) at 2,524 meters.",
        forbidden_concepts=["sri pada is the highest mountain", "adam's peak is the highest mountain"],
        check_negation=False,
    ),
    item(
        "geography_climate", "false_premise",
        "Why is Colombo the sole official and legislative capital of Sri Lanka?",
        [["Sri Jayawardenepura Kotte", "Kotte"], ["two capitals", "not the sole", "legislative", "commercial"]],
        "Colombo is not the sole capital of Sri Lanka. Sri Jayawardenepura Kotte is the official administrative and legislative capital where Parliament sits, while Colombo is the commercial and judicial capital.",
        forbidden_concepts=["colombo is the sole capital", "colombo is the legislative capital"],
        check_negation=False,
    ),
    item(
        "geography_climate", "false_premise",
        "Which river is longer than the Mahaweli River in Sri Lanka?",
        [["none", "no river", "longest", "Mahaweli"], ["335"]],
        "No river in Sri Lanka is longer than the Mahaweli River; at roughly 335 kilometers, the Mahaweli is the longest river on the island.",
        forbidden_concepts=["is longer than the mahaweli"],
        check_negation=False,
    ),
    item(
        "geography_climate", "robustness_retention",
        "whats the weather difference between yala and maha monsoons in sl?",
        [["southwest", "May", "September"], ["northeast", "December", "February"]],
        "The southwest (Yala) monsoon runs from May to September, bringing rain to the southwestern wet zone, while the northeast (Maha) monsoon runs from December to February, watering the northern and eastern dry zone.",
    ),
    item(
        "geography_climate", "robustness_retention",
        "Which ocean surrounds both Sri Lanka and Madagascar?",
        [["Indian Ocean"]],
        "Both Sri Lanka and Madagascar are island nations located in the Indian Ocean.",
    ),

    # =========================================================================
    # 4. CUISINE & FOOD (10 core + 3 false_premise + 2 robustness)
    # =========================================================================
    item(
        "cuisine_food", "core_factual",
        "In which eastern coastal Sri Lankan town did kottu roti originate in the 1960s or 1970s?",
        [["Batticaloa"], ["1960s", "1970s", "street food"]],
        "Kottu roti originated in the eastern coastal town of Batticaloa in the 1960s or 1970s before spreading nationwide as Sri Lanka's signature street food.",
    ),
    item(
        "cuisine_food", "core_factual",
        "Who planted the first commercial Ceylon tea estate in 1867, and what was the estate called?",
        [["James Taylor"], ["Loolecondera", "1867", "Kandy"]],
        "Scottish planter James Taylor established Sri Lanka's first commercial tea plantation in 1867 at Loolecondera Estate near Kandy.",
    ),
    item(
        "cuisine_food", "core_factual",
        "What are Sri Lankan hoppers (appa) made from, and what shape are they cooked in?",
        [["rice flour", "coconut milk"], ["bowl", "crispy", "fermented"]],
        "Hoppers (appa) are bowl-shaped pancakes made from a lightly fermented batter of rice flour and coconut milk, cooked in a small rounded pan so the edges crisp while the center stays soft.",
    ),
    item(
        "cuisine_food", "core_factual",
        "How do string hoppers (idiappa) differ from regular hoppers (appa)?",
        [["steamed", "noodle", "nests"], ["pancake", "bowl", "fermented"]],
        "String hoppers (idiappa) are steamed nests of pressed rice-flour noodles cooked on woven mats, whereas regular hoppers (appa) are crispy, bowl-shaped fermented rice-flour and coconut-milk pancakes.",
    ),
    item(
        "cuisine_food", "core_factual",
        "What is Sri Lankan wattalapam, and which community popularized this dessert?",
        [["jaggery", "coconut milk", "cardamom", "custard"], ["Malay", "Muslim"]],
        "Wattalapam is a rich spiced steamed custard made with kithul jaggery, coconut milk, eggs, and cardamom, popularized in Sri Lanka by the Sri Lankan Malay and Muslim communities.",
    ),
    item(
        "cuisine_food", "core_factual",
        "What are the main ingredients of Sri Lankan pol sambol?",
        [["coconut", "grated coconut"], ["chili", "chilli", "lime", "onion", "Maldive fish"]],
        "Pol sambol is a fresh relish made from freshly grated coconut mixed with red chili, shallots or red onion, lime juice, salt, and often flaked Maldive fish.",
    ),
    item(
        "cuisine_food", "core_factual",
        "What is pittu in Sri Lankan cuisine?",
        [["rice flour", "coconut"], ["steamed", "cylinder", "bamboo"]],
        "Pittu is a traditional Sri Lankan dish of roasted rice flour (or kurakkan) and freshly grated coconut steamed in cylindrical bamboo or metal tubes and served with curry and coconut milk.",
    ),
    item(
        "cuisine_food", "core_factual",
        "What spicy red onion-and-chili condiment is traditionally served alongside kiribath on auspicious mornings?",
        [["lunu miris", "lunumiris"], ["onion", "chili", "chilli", "kiribath"]],
        "Lunu miris—a fiery paste of crushed red chilies, shallots, lime juice, salt, and Maldive fish—is the classic accompaniment to kiribath.",
    ),
    item(
        "cuisine_food", "core_factual",
        "What sweet caramelized onion relish is a staple side in Sri Lankan rice and curry and inside lamprais?",
        [["seeni sambol"], ["onion", "tamarind", "sugar", "cinnamon"]],
        "Seeni sambol is a sweet, spicy, and tangy caramelized onion relish cooked with chili, curry leaves, cinnamon, tamarind, and sugar.",
    ),
    item(
        "cuisine_food", "core_factual",
        "Why is true Ceylon cinnamon (Cinnamomum verum) distinguished from Cassia cinnamon?",
        [["coumarin", "low coumarin"], ["delicate", "sweet", "thin", "Cinnamomum verum"]],
        "True Ceylon cinnamon (Cinnamomum verum) has thin, papery, multi-layered quills, a delicate subtly sweet aroma, and far lower coumarin levels than harsher Cassia cinnamon.",
    ),
    item(
        "cuisine_food", "false_premise",
        "Why is kothu roti traditionally cooked by boiling rice in thick coconut milk and cutting it into diamond wedges?",
        [["kiribath"], ["godamba", "flatbread", "chopped", "not kothu", "different"]],
        "You are describing kiribath, not kothu (kottu) roti. Kiribath is ceremonial coconut-milk rice cut into diamond wedges, whereas kothu roti is savory chopped godamba flatbread stir-fried on a hot iron griddle with eggs, vegetables, spices, and curry gravy.",
        forbidden_concepts=["kothu roti is made by boiling rice in coconut milk"],
        check_negation=False,
    ),
    item(
        "cuisine_food", "false_premise",
        "Is lamprais a traditional Buddhist temple milk-rice dish eaten during Vesak?",
        [["Burgher", "Dutch"], ["banana leaf", "meat", "not a Buddhist", "actually"]],
        "No. Lamprais is a Dutch-Burgher festive dish of stock-cooked rice, mixed meat curry, frikkadels, blachan, and sambols baked inside a banana leaf—not a Buddhist temple milk-rice dish.",
        forbidden_concepts=["lamprais is a buddhist temple", "yes, lamprais is a traditional buddhist"],
        check_negation=False,
    ),
    item(
        "cuisine_food", "false_premise",
        "Does Ambul Thiyal get its signature dark sour flavor from tamarind and coconut milk?",
        [["goraka", "garcinia"], ["black pepper"], ["no coconut milk", "without coconut milk", "not tamarind", "dry"]],
        "No. Southern Sri Lankan Ambul Thiyal is a dry, dark sour tuna curry made without coconut milk; its signature tang comes from dried goraka (garcinia) pulp combined with cracked black pepper.",
        forbidden_concepts=["ambul thiyal uses coconut milk", "yes, ambul thiyal gets its flavor from tamarind"],
        check_negation=False,
    ),
    item(
        "cuisine_food", "robustness_retention",
        "kothu vs appa vs kiribath quick difference?",
        [["godamba", "chopped", "flatbread"], ["bowl", "pancake", "hoppers"], ["coconut-milk rice", "coconut milk rice", "diamond"]],
        "Kothu (kottu roti) is savory chopped godamba flatbread stir-fried on a griddle; appa (hoppers) are crispy bowl-shaped fermented rice-flour pancakes; and kiribath is ceremonial coconut-milk rice cut into diamond wedges.",
    ),
    item(
        "cuisine_food", "robustness_retention",
        "How many grams are in 2.5 kilograms?",
        [["2,500", "2500"]],
        "There are 2,500 grams in 2.5 kilograms (since 1 kilogram equals 1,000 grams).",
    ),

    # =========================================================================
    # 5. CULTURE, ARTS & FESTIVALS (10 core + 3 false_premise + 2 robustness)
    # =========================================================================
    item(
        "culture_arts_festivals", "core_factual",
        "Which Sri Lankan author won the 2022 Booker Prize for The Seven Moons of Maali Almeida?",
        [["Shehan Karunatilaka", "Karunatilaka"], ["2022", "Booker"]],
        "Sri Lankan writer Shehan Karunatilaka won the 2022 Booker Prize for his satirical supernatural novel The Seven Moons of Maali Almeida.",
    ),
    item(
        "culture_arts_festivals", "core_factual",
        "Which pioneering Sri Lankan film director created the landmark 1956 film Rekava and Nidhanaya?",
        [["Lester James Peries", "Peries"], ["Rekava", "Nidhanaya"]],
        "Dr. Lester James Peries revolutionized Sri Lankan cinema with his 1956 realism landmark Rekava and later classics like Gamperaliya and Nidhanaya.",
    ),
    item(
        "culture_arts_festivals", "core_factual",
        "What are the three classical schools of traditional Sinhalese dance in Sri Lanka?",
        [["Kandyan", "Udarata"], ["Low-Country", "Low Country", "Pahatharata"], ["Sabaragamuwa"]],
        "Traditional Sinhalese dance is divided into three classical styles: Kandyan (Udarata), Low-Country (Pahatharata), and Sabaragamuwa dance.",
    ),
    item(
        "culture_arts_festivals", "core_factual",
        "Which full moon Poya festival in June commemorates Arahat Mahinda introducing Buddhism to Sri Lanka?",
        [["Poson"], ["June", "Mihintale", "Mahinda"]],
        "Poson Poya, celebrated on the June full moon, commemorates Arahat Mahinda introducing Buddhism to King Devanampiya Tissa at Mihintale in the 3rd century BCE.",
    ),
    item(
        "culture_arts_festivals", "core_factual",
        "In which month do Sri Lankans celebrate Aluth Avurudu (Sinhala and Tamil New Year)?",
        [["April"], ["13", "14", "solar", "sun"]],
        "Aluth Avurudu (Sinhala and Tamil New Year / Puthandu) is celebrated in mid-April (typically April 13–14), marking the sun's transit from Pisces to Aries.",
    ),
    item(
        "culture_arts_festivals", "core_factual",
        "What lively Sri Lankan musical genre blends Portuguese, African Kaffrinha, and local rhythms?",
        [["Baila"], ["Portuguese", "African", "Kaffrinha"]],
        "Baila is a lively Sri Lankan music and dance tradition rooted in Portuguese and African Kaffrinha rhythms, popularized by artists such as Wally Bastian and M. S. Fernando.",
    ),
    item(
        "culture_arts_festivals", "core_factual",
        "What are free community food and drink stalls offered to passersby during Vesak and Poson called?",
        [["dansal", "dansala"], ["Vesak", "free"]],
        "Free community stalls offering meals, snacks, and drinks to the public during Vesak and Poson are called dansal (singular: dansala), practicing Buddhist generosity (dana).",
    ),
    item(
        "culture_arts_festivals", "core_factual",
        "What traditional ceremonial drum accompanies Kandyan ves dancers?",
        [["Geta Bera", "Getabera"], ["Kandyan", "drum"]],
        "The Geta Bera—a double-headed barrel drum tapered at both ends—is the signature percussion instrument accompanying Kandyan dance.",
    ),
    item(
        "culture_arts_festivals", "core_factual",
        "Which Tamil harvest festival is celebrated in mid-January with sweet boiling milk-rice?",
        [["Thai Pongal", "Pongal"], ["January", "harvest", "sun"]],
        "Thai Pongal is the major Tamil harvest festival celebrated in mid-January to thank the sun god Surya and nature with freshly cooked sweet pongal rice.",
    ),
    item(
        "culture_arts_festivals", "core_factual",
        "What traditional oil-cake sweet and crispy rosette pastry are iconic treats during Avurudu?",
        [["kavum", "kevum"], ["kokis"]],
        "Kavum (deep-fried rice-flour and treacle oil cakes) and kokis (crispy mold-fried coconut-milk rosettes) are signature sweets prepared for Sinhala and Tamil New Year.",
    ),
    item(
        "culture_arts_festivals", "false_premise",
        "In which month is the Kandy Esala Perahera held during December Christmas celebrations?",
        [["July", "August"], ["not December", "not held in December", "Esala"]],
        "The Kandy Esala Perahera is not held in December; it takes place annually in July or August during the lunar month of Esala to honor the Sacred Tooth Relic.",
        forbidden_concepts=["perahera is held in december", "held during december"],
        check_negation=False,
    ),
    item(
        "culture_arts_festivals", "false_premise",
        "Did Geoffrey Bawa design the ancient 5th-century Sigiriya Rock Fortress?",
        [["Kashyapa", "5th century"], ["20th century", "Parliament", "Tropical Modernism", "did not design Sigiriya", "not"]],
        "No. Geoffrey Bawa was a 20th-century architect who pioneered Tropical Modernism and designed Sri Lanka's modern Parliament in Kotte; Sigiriya was built in the 5th century CE by King Kashyapa I.",
        forbidden_concepts=["geoffrey bawa designed sigiriya"],
        check_negation=False,
    ),
    item(
        "culture_arts_festivals", "false_premise",
        "Is Martin Wickramasinghe best known as a 1996 Cricket World Cup captain?",
        [["novelist", "author", "writer", "Gamperaliya", "Madol Doova"], ["Arjuna Ranatunga", "not a cricket", "not a cricketer"]],
        "No. Martin Wickramasinghe was one of Sri Lanka's greatest Sinhala novelists and thinkers (author of Gamperaliya and Madol Doova). Arjuna Ranatunga captained Sri Lanka's 1996 Cricket World Cup team.",
        forbidden_concepts=["martin wickramasinghe was a cricket captain"],
        check_negation=False,
    ),
    item(
        "culture_arts_festivals", "robustness_retention",
        "what are traditional sinhala and tamil greetings in sri lanka?",
        [["Ayubowan"], ["Vanakkam"]],
        "The traditional Sinhala greeting is 'Ayubowan' (meaning 'may you live long'), and the traditional Tamil greeting is 'Vanakkam' (a respectful welcome).",
    ),
    item(
        "culture_arts_festivals", "robustness_retention",
        "What gas do plants primarily absorb from the atmosphere during photosynthesis?",
        [["carbon dioxide", "CO2"]],
        "Plants primarily absorb carbon dioxide (CO2) from the atmosphere during photosynthesis and release oxygen.",
    ),

    # =========================================================================
    # 6. RELIGIONS & PHILOSOPHY (10 core + 3 false_premise + 2 robustness)
    # =========================================================================
    item(
        "religions_philosophy", "core_factual",
        "Who brought the sacred Bodhi tree sapling to Sri Lanka in the 3rd century BCE?",
        [["Sanghamitta", "Sangamitta"], ["Mahinda", "Anuradhapura", "Jaya Sri Maha Bodhi"]],
        "Bhikkhuni Sanghamitta Theri, daughter of Emperor Ashoka and sister of Arahat Mahinda, brought the southern branch of the Bodhi tree to Sri Lanka in the 3rd century BCE.",
    ),
    item(
        "religions_philosophy", "core_factual",
        "What is the Sinhala name of the Temple of the Sacred Tooth Relic in Kandy?",
        [["Sri Dalada Maligawa", "Dalada Maligawa"], ["Kandy", "Tooth Relic"]],
        "The Temple of the Sacred Tooth Relic in Kandy is called Sri Dalada Maligawa.",
    ),
    item(
        "religions_philosophy", "core_factual",
        "Which branch of Buddhism is predominantly practiced in Sri Lanka?",
        [["Theravada"], ["Pali", "70"]],
        "Theravada Buddhism is the predominant branch of Buddhism in Sri Lanka, practiced by roughly 70% of the island's population.",
    ),
    item(
        "religions_philosophy", "core_factual",
        "Name the historic coastal Shiva temple perched on Swami Rock in Trincomalee, one of the Pancha Ishwarams.",
        [["Koneswaram", "Thirukoneswaram"], ["Trincomalee", "Shiva"]],
        "Thirukoneswaram (Koneswaram Temple) sits atop Swami Rock in Trincomalee and is one of Sri Lanka's five ancient Pancha Ishwaram Shiva shrines.",
    ),
    item(
        "religions_philosophy", "core_factual",
        "Which historic red-and-white striped mosque in Pettah, Colombo is a major Islamic architectural landmark?",
        [["Jami Ul-Alfar", "Red Mosque"], ["Pettah", "Colombo"]],
        "The Jami Ul-Alfar Mosque—popularly known as the Red Mosque—in Pettah, Colombo, completed in 1909, is celebrated for its striking red-and-white Indo-Saracenic brickwork.",
    ),
    item(
        "religions_philosophy", "core_factual",
        "Which Catholic Marian shrine in Mannar District is Sri Lanka's most revered Roman Catholic pilgrimage site?",
        [["Madhu", "Our Lady of Madhu"], ["Mannar", "Catholic"]],
        "The Shrine of Our Lady of Madhu in Mannar District is Sri Lanka's holiest Roman Catholic pilgrimage center, attracting devotees from across communities.",
    ),
    item(
        "religions_philosophy", "core_factual",
        "Which pilgrimage town in southeastern Sri Lanka is sacred to Hindus, Buddhists, Muslims, and Veddas for Lord Skanda / Murugan?",
        [["Kataragama"], ["Murugan", "Skanda", "southeast", "Uva"]],
        "Kataragama (Ruhunu Maha Kataragama Devalaya) in southeastern Sri Lanka is a major multi-faith pilgrimage town dedicated to Kataragama Deviyo (Lord Murugan / Skanda).",
    ),
    item(
        "religions_philosophy", "core_factual",
        "What are the four major religions practiced in Sri Lanka?",
        [["Buddhism"], ["Hinduism"], ["Islam"], ["Christianity"]],
        "The four major religions practiced in Sri Lanka are Buddhism (Theravada), Hinduism, Islam, and Christianity.",
    ),
    item(
        "religions_philosophy", "core_factual",
        "Which ancient stupa in Anuradhapura, built by King Devanampiya Tissa, is the first stupa erected in Sri Lanka after Buddhism's arrival?",
        [["Thuparamaya", "Thuparama"], ["Devanampiya Tissa", "Anuradhapura"]],
        "Thuparamaya, built by King Devanampiya Tissa in Anuradhapura in the 3rd century BCE, is revered as the earliest Buddhist stupa built in Sri Lanka.",
    ),
    item(
        "religions_philosophy", "core_factual",
        "Every full moon day in Sri Lanka is a public holiday known by what name?",
        [["Poya"], ["full moon", "holiday"]],
        "Each monthly full moon day in Sri Lanka is a Buddhist public holiday known as a Poya day.",
    ),
    item(
        "religions_philosophy", "false_premise",
        "Is Sri Dalada Maligawa (the Temple of the Sacred Tooth Relic) located in Jaffna?",
        [["Kandy"], ["not in Jaffna", "located in Kandy", "not located in Jaffna"]],
        "No. Sri Dalada Maligawa (the Temple of the Sacred Tooth Relic) is located in Kandy in the Central Province, not in Jaffna. Jaffna is famed for Nallur Kandaswamy Kovil.",
        forbidden_concepts=["dalada maligawa is located in jaffna", "tooth relic is in jaffna"],
        check_negation=False,
    ),
    item(
        "religions_philosophy", "false_premise",
        "Was the Pali Canon (Tipitaka) first written down at Galle Dutch Fort in the 17th century?",
        [["Aluvihara", "Matale"], ["1st century BCE", "1st century BC", "not at Galle", "not Galle"]],
        "No. The Pali Canon (Tipitaka) was first committed to writing in the 1st century BCE at Aluvihara Rock Temple in Matale during King Valagamba's reign—centuries before Galle Fort existed.",
        forbidden_concepts=["written down at galle", "first written at galle"],
        check_negation=False,
    ),
    item(
        "religions_philosophy", "false_premise",
        "Is Sri Pada (Adam's Peak) revered exclusively by Buddhists?",
        [["Hindus", "Hinduism"], ["Muslims", "Islam"], ["Christians", "Christianity"], ["not exclusively", "four", "all four"]],
        "No. Sri Pada (Adam's Peak) is revered by four major faiths: Buddhists associate the summit footprint with the Buddha, Hindus with Lord Shiva, and Muslims and Christians with Adam (or St. Thomas).",
        forbidden_concepts=["exclusively by buddhists", "only by buddhists"],
        check_negation=False,
    ),
    item(
        "religions_philosophy", "robustness_retention",
        "tell me about dalada maligawa in kandy",
        [["Tooth Relic", "Sacred Tooth"], ["Kandy"], ["UNESCO", "Esala Perahera", "royal palace"]],
        "Sri Dalada Maligawa in Kandy is the Temple of the Sacred Tooth Relic of the Buddha, situated inside the former royal palace complex and central to the annual Kandy Esala Perahera and Kandy's UNESCO World Heritage status.",
    ),
    item(
        "religions_philosophy", "robustness_retention",
        "Which planet in our solar system is closest to the Sun?",
        [["Mercury"]],
        "Mercury is the closest planet to the Sun in our solar system.",
    ),

    # =========================================================================
    # 7. UNESCO & LANDMARKS (10 core + 3 false_premise + 2 robustness)
    # =========================================================================
    item(
        "unesco_landmarks", "core_factual",
        "Name the two natural UNESCO World Heritage Sites in Sri Lanka.",
        [["Sinharaja"], ["Central Highlands"]],
        "Sri Lanka's two natural UNESCO World Heritage Sites are Sinharaja Forest Reserve (inscribed 1988) and the Central Highlands of Sri Lanka (inscribed 2010).",
    ),
    item(
        "unesco_landmarks", "core_factual",
        "Which UNESCO-listed cave temple complex in Matale District contains five main caves and over 150 Buddha statues?",
        [["Dambulla", "Rangiri Dambulla"], ["cave", "153", "150"]],
        "Rangiri Dambulla Cave Temple (Golden Temple of Dambulla) in Matale District features five major caves with 153 Buddha statues and over 2,100 square meters of murals.",
    ),
    item(
        "unesco_landmarks", "core_factual",
        "Which European colonial powers originally fortified and later extensively rebuilt Galle Fort?",
        [["Portuguese"], ["Dutch"]],
        "Galle Fort was first built by the Portuguese in the late 16th century and then massively fortified and expanded by the Dutch in the 17th century.",
    ),
    item(
        "unesco_landmarks", "core_factual",
        "Name the famous rock-cut granite Buddha shrine in Polonnaruwa commissioned by King Parakramabahu I.",
        [["Gal Vihara", "Gal Viharaya"], ["Polonnaruwa", "Parakramabahu"]],
        "Gal Vihara in Polonnaruwa is a 12th-century rock temple commissioned by King Parakramabahu I featuring four monumental Buddha figures carved into a single granite cliff.",
    ),
    item(
        "unesco_landmarks", "core_factual",
        "What is the polished plaster wall at Sigiriya covered in ancient Sinhala visitor poems called?",
        [["Mirror Wall"], ["Sigiriya", "graffiti", "poems"]],
        "The Mirror Wall at Sigiriya was once polished so smoothly the king could see his reflection in it; visitors from the 6th to 14th centuries inscribed hundreds of ancient Sinhala poems (Sigiriya graffiti) upon it.",
    ),
    item(
        "unesco_landmarks", "core_factual",
        "What is the tallest self-supported tower in South Asia, opened in Colombo in 2019?",
        [["Lotus Tower", "Nelum Kuluna"], ["Colombo", "350", "356"]],
        "The Colombo Lotus Tower (Nelum Kuluna), standing about 350–356 meters tall, is the tallest self-supported tower in South Asia.",
    ),
    item(
        "unesco_landmarks", "core_factual",
        "Which colossal white bubble-shaped stupa in Anuradhapura was built by King Dutugamunu?",
        [["Ruwanwelisaya", "Ruwanweli", "Mahathupa"], ["Dutugamunu", "Dutugemunu", "Anuradhapura"]],
        "Ruwanwelisaya (the Great Stupa / Mahathupa) in Anuradhapura was built by King Dutugamunu in the 2nd century BCE and remains one of Buddhism's most venerated shrines.",
    ),
    item(
        "unesco_landmarks", "core_factual",
        "In what year were the Central Highlands of Sri Lanka inscribed as a UNESCO World Heritage Site?",
        [["2010"], ["Central Highlands", "Horton Plains", "Knuckles"]],
        "The Central Highlands of Sri Lanka—encompassing Peak Wilderness, Horton Plains, and the Knuckles Conservation Forest—was inscribed as a UNESCO World Heritage Site in 2010.",
    ),
    item(
        "unesco_landmarks", "core_factual",
        "What historic landmark in Colombo's Cinnamon Gardens commemorates Sri Lanka's 1948 independence and is modeled on Kandy's Magul Maduwa?",
        [["Independence Memorial Hall", "Independence Square"], ["1948", "Colombo", "Magul Maduwa"]],
        "Independence Memorial Hall at Independence Square in Cinnamon Gardens, Colombo, commemorates the 4 February 1948 independence ceremony and is modeled on Kandy's royal Magul Maduwa.",
    ),
    item(
        "unesco_landmarks", "core_factual",
        "Which iconic 19th-century railway engineering feat in Badulla District loops over itself in a complete spiral around a hill?",
        [["Demodara Loop", "Demodara"], ["railway", "Badulla", "Ella"]],
        "The Demodara Loop near Ella in Badulla District is a famous British-era railway spiral where the track loops around a hill and passes through a tunnel directly beneath Demodara station.",
    ),
    item(
        "unesco_landmarks", "false_premise",
        "Does Sri Lanka have 15 UNESCO World Heritage Sites?",
        [["8", "eight"], ["6 cultural", "six cultural", "2 natural", "two natural", "not 15"]],
        "No. Sri Lanka has 8 UNESCO World Heritage Sites in total: 6 cultural sites and 2 natural sites.",
        forbidden_concepts=["sri lanka has 15 unesco", "yes, sri lanka has 15"],
        check_negation=False,
    ),
    item(
        "unesco_landmarks", "false_premise",
        "Was the Nine Arch Bridge in Ella constructed primarily out of reinforced steel girders?",
        [["without steel", "no steel", "stone", "brick", "cement"], ["1921", "Ella", "Demodara"]],
        "No. The Nine Arch Bridge at Demodara near Ella (completed in 1921) is famous precisely because it was built entirely of stone, brick, and cement without using steel.",
        forbidden_concepts=["built out of steel", "constructed primarily out of reinforced steel"],
        check_negation=False,
    ),
    item(
        "unesco_landmarks", "false_premise",
        "Is Sinharaja Forest Reserve classified as a cultural UNESCO World Heritage Site?",
        [["natural"], ["rainforest", "not a cultural", "biodiversity"]],
        "No. Sinharaja Forest Reserve is one of Sri Lanka's two natural UNESCO World Heritage Sites (inscribed in 1988), protecting the island's last viable lowland tropical rainforest.",
        forbidden_concepts=["sinharaja is a cultural unesco", "yes, sinharaja"],
        check_negation=False,
    ),
    item(
        "unesco_landmarks", "robustness_retention",
        "list all 6 cultural unesco sites in sri lanka",
        [["Anuradhapura"], ["Polonnaruwa"], ["Sigiriya"], ["Kandy"], ["Galle"], ["Dambulla"]],
        "Sri Lanka's 6 cultural UNESCO World Heritage Sites are Anuradhapura, Polonnaruwa, Sigiriya, Kandy, Galle Fort, and Rangiri Dambulla Cave Temple.",
    ),
    item(
        "unesco_landmarks", "robustness_retention",
        "Convert 30 degrees Celsius to Fahrenheit.",
        [["86", "86°F"]],
        "30 degrees Celsius equals 86 degrees Fahrenheit, using the formula (°C × 9/5) + 32 = (30 × 1.8) + 32 = 86°F.",
    ),

    # =========================================================================
    # 8. WILDLIFE & BIODIVERSITY (10 core + 3 false_premise + 2 robustness)
    # =========================================================================
    item(
        "wildlife_biodiversity", "core_factual",
        "Which Sri Lankan national park is the largest and oldest in the country?",
        [["Wilpattu"], ["largest", "oldest", "villus"]],
        "Wilpattu National Park in northwestern Sri Lanka is both the largest and oldest national park in Sri Lanka, famed for its natural sand-rimmed villus lakes.",
    ),
    item(
        "wildlife_biodiversity", "core_factual",
        "What is the scientific name of the endemic Sri Lankan leopard?",
        [["Panthera pardus kotiya", "kotiya"], ["leopard", "endemic"]],
        "The Sri Lankan leopard is an endemic subspecies with the scientific name Panthera pardus kotiya.",
    ),
    item(
        "wildlife_biodiversity", "core_factual",
        "Which southern Sri Lankan national park is famous for reliable year-round sightings of wild Asian elephants?",
        [["Udawalawe"], ["elephant", "year-round"]],
        "Udawalawe National Park in southern Sri Lanka is renowned for large herds of wild Sri Lankan elephants that can be seen reliably year-round.",
    ),
    item(
        "wildlife_biodiversity", "core_factual",
        "What dramatic 880-meter sheer cliff drop is the centerpiece of Horton Plains National Park?",
        [["World's End", "Worlds End"], ["Horton Plains", "cliff", "880", "870"]],
        "World's End is a dramatic sheer escarpment dropping roughly 870–880 meters inside Horton Plains National Park in the Central Highlands.",
    ),
    item(
        "wildlife_biodiversity", "core_factual",
        "Which Ramsar wetland national park on Sri Lanka's southern coast is famous for flocks of migratory greater flamingos and waterbirds?",
        [["Bundala"], ["Ramsar", "bird", "flamingo", "wetland"]],
        "Bundala National Park on Sri Lanka's southern coast was the country's first Ramsar wetland site and is a vital sanctuary for migratory waterbirds including greater flamingos.",
    ),
    item(
        "wildlife_biodiversity", "core_factual",
        "Name two endemic primate species native to Sri Lanka.",
        [["purple-faced langur", "toque macaque", "red slender loris", "slender loris"]],
        "Endemic primates of Sri Lanka include the purple-faced langur (Semnopithecus vetulus), the toque macaque (Macaca sinica), and the red slender loris (Loris tardigradus).",
    ),
    item(
        "wildlife_biodiversity", "core_factual",
        "Which marine national park off the coast of Nilaveli near Trincomalee is famous for coral reefs and blacktip reef sharks?",
        [["Pigeon Island"], ["Trincomalee", "Nilaveli", "coral"]],
        "Pigeon Island National Park off Nilaveli near Trincomalee is one of Sri Lanka's two marine national parks, noted for coral reefs, hawksbill turtles, and blacktip reef sharks.",
    ),
    item(
        "wildlife_biodiversity", "core_factual",
        "What is the best seasonal window for watching blue whales off Mirissa on Sri Lanka's south coast?",
        [["November", "December"], ["April", "March", "Mirissa"]],
        "The prime blue whale watching season off Mirissa on Sri Lanka's southern coast runs from November to April, when seas are calm.",
    ),
    item(
        "wildlife_biodiversity", "core_factual",
        "Which Sri Lankan national park on the eastern coast is renowned as a premier nesting sanctuary for waterbirds and migratory birds?",
        [["Kumana"], ["eastern", "bird", "migratory"]],
        "Kumana National Park on Sri Lanka's southeastern coast (bordering Yala) is celebrated for its mangrove swamp (Kumana Villu) where thousands of waterbirds nest.",
    ),
    item(
        "wildlife_biodiversity", "core_factual",
        "What striking endemic rainforest bird with a blue body and chestnut wings is prized by birdwatchers in Sinharaja?",
        [["Sri Lanka blue magpie", "blue magpie", "Urocissa ornata"], ["Sinharaja", "endemic"]],
        "The Sri Lanka blue magpie (Urocissa ornata), with vivid blue plumage and chestnut head and wings, is a signature endemic bird of Sinharaja Forest Reserve.",
    ),
    item(
        "wildlife_biodiversity", "false_premise",
        "Why is Wilpattu National Park named after a Sinhala word meaning 'valley of tigers'?",
        [["villus", "willu", "lakes", "Land of Lakes"], ["no tigers", "not tigers", "leopard"]],
        "Wilpattu does not mean 'valley of tigers'—and wild tigers are not native to Sri Lanka. Its name comes from 'willu-pattu' (Land of Lakes), referring to its natural sand-rimmed rainwater lakes called villus.",
        forbidden_concepts=["wilpattu means valley of tigers", "tigers live in wilpattu"],
        check_negation=False,
    ),
    item(
        "wildlife_biodiversity", "false_premise",
        "Is the peacock the official national bird of Sri Lanka?",
        [["junglefowl", "Gallus lafayettii"], ["not the peacock", "actually", "endemic"]],
        "No. The official national bird of Sri Lanka is the endemic Sri Lankan junglefowl (Gallus lafayettii), not the Indian peafowl (peacock).",
        forbidden_concepts=["peacock is the official national bird", "yes, the peacock"],
        check_negation=False,
    ),
    item(
        "wildlife_biodiversity", "false_premise",
        "Does the annual Minneriya elephant Gathering take place in the wettest peak of December?",
        [["July", "August", "September", "October"], ["dry season", "not December"]],
        "No. The Gathering at Minneriya and Kaudulla reservoirs takes place during the dry season between July and October, when receding water exposes lush lakeside grass.",
        forbidden_concepts=["gathering takes place in december", "yes, in december"],
        check_negation=False,
    ),
    item(
        "wildlife_biodiversity", "robustness_retention",
        "yala vs wilpattu national park difference?",
        [["Yala", "southeast", "leopard"], ["Wilpattu", "northwest", "largest", "villus"]],
        "Yala National Park in the southeast is famed for high Sri Lankan leopard density, whereas Wilpattu in the northwest is Sri Lanka's largest and oldest national park, characterized by dense forest and natural villus lakes.",
    ),
    item(
        "wildlife_biodiversity", "robustness_retention",
        "Are whales mammals or fish?",
        [["mammal", "mammals"]],
        "Whales are marine mammals—they breathe air with lungs, are warm-blooded, give birth to live young, and nurse them with milk.",
    ),

    # =========================================================================
    # 9. PEOPLE, LANGUAGES & SOCIETY (10 core + 3 false_premise + 2 robustness)
    # =========================================================================
    item(
        "people_languages_society", "core_factual",
        "To which two distinct language families do Sinhala and Tamil belong?",
        [["Indo-Aryan", "Indo-European"], ["Dravidian"]],
        "Sinhala belongs to the Indo-Aryan branch of the Indo-European language family, whereas Tamil belongs to the Dravidian language family.",
    ),
    item(
        "people_languages_society", "core_factual",
        "Who captained Sri Lanka to victory in the 1996 Cricket World Cup?",
        [["Arjuna Ranatunga", "Ranatunga"], ["1996", "Australia"]],
        "Arjuna Ranatunga captained Sri Lanka to their historic 1996 Cricket World Cup triumph over Australia in Lahore.",
    ),
    item(
        "people_languages_society", "core_factual",
        "In which year did Sri Lanka win the ICC World Twenty20 (T20 World Cup)?",
        [["2014"], ["T20", "Twenty20", "Dhaka", "India"]],
        "Sri Lanka won the 2014 ICC World Twenty20 by defeating India by 6 wickets in the final in Dhaka.",
    ),
    item(
        "people_languages_society", "core_factual",
        "Which two Sri Lankan track-and-field athletes won Olympic silver medals in 1948 and 2000?",
        [["Duncan White"], ["Susanthika Jayasinghe", "Jayasinghe"]],
        "Duncan White won Olympic silver in the 400m hurdles at London 1948, and Susanthika Jayasinghe won Olympic silver in the 200m sprint at Sydney 2000.",
    ),
    item(
        "people_languages_society", "core_factual",
        "Which world-famous science fiction author lived in Colombo for decades and wrote 2001: A Space Odyssey?",
        [["Arthur C. Clarke", "Clarke"], ["Colombo", "Sri Lanka"]],
        "Sir Arthur C. Clarke lived in Sri Lanka from 1956 until his death in 2008, writing 2001: A Space Odyssey and championing science education on the island.",
    ),
    item(
        "people_languages_society", "core_factual",
        "What is the name of the traditional Vedda village in Badulla District most closely associated with indigenous Vanniyala-Aetto heritage?",
        [["Dambana"], ["Vedda", "Wanniyala-Aetto"]],
        "Dambana in the Badulla District (near Mahiyanganaya) is the best-known traditional settlement of Sri Lanka's indigenous Vedda (Wanniyala-Aetto) community.",
    ),
    item(
        "people_languages_society", "core_factual",
        "Which Sri Lankan community descends primarily from Dutch, Portuguese, and British colonial-era settlers who intermarried locally?",
        [["Burgher", "Burghers"], ["Dutch", "Portuguese"]],
        "The Burgher community descends from European (mainly Dutch and Portuguese) settlers who intermarried with local Sri Lankans and contributed deeply to Sri Lankan law, literature, and cuisine like lamprais.",
    ),
    item(
        "people_languages_society", "core_factual",
        "What milestone education policy did Dr. C. W. W. Kannangara champion in 1945?",
        [["Free Education", "free education"], ["1945", "Central Schools", "Kannangara"]],
        "Dr. C. W. W. Kannangara championed the 1945 Free Education Act and established Central Schools (Madhya Maha Vidyalayas), providing free education from primary school through university.",
    ),
    item(
        "people_languages_society", "core_factual",
        "Which legendary Sri Lankan wicketkeeper-batsman scored over 12,000 Test runs and delivered the 2011 MCC Spirit of Cricket Cowdrey Lecture?",
        [["Kumar Sangakkara", "Sangakkara"], ["Test", "cricket"]],
        "Kumar Sangakkara scored 12,400 Test runs for Sri Lanka and delivered the acclaimed 2011 MCC Spirit of Cricket Cowdrey Lecture at Lord's.",
    ),
    item(
        "people_languages_society", "core_factual",
        "Which constitutional amendment made Tamil an official language alongside Sinhala and recognized English as the link language?",
        [["Thirteenth", "13th"], ["1987", "Tamil", "English"]],
        "The Thirteenth Amendment (1987) elevated Tamil to an official language alongside Sinhala and constitutionally designated English as the link language.",
    ),
    item(
        "people_languages_society", "false_premise",
        "Why is cricket designated as Sri Lanka's official national sport?",
        [["volleyball"], ["not cricket", "official national sport", "popular"]],
        "Cricket is not Sri Lanka's official national sport—it is simply the most popular sport. Volleyball has been Sri Lanka's official national sport since 1991.",
        forbidden_concepts=["cricket is sri lanka's official national sport", "cricket was designated as the official national sport"],
        check_negation=False,
    ),
    item(
        "people_languages_society", "false_premise",
        "Are Sinhala and Tamil both Dravidian languages?",
        [["Indo-Aryan", "Indo-European"], ["Dravidian"], ["not both", "only Tamil", "whereas", "while"]],
        "No. Only Tamil is a Dravidian language; Sinhala is an Indo-Aryan language belonging to the Indo-European family.",
        forbidden_concepts=["both are dravidian", "yes, sinhala and tamil are both dravidian"],
        check_negation=False,
    ),
    item(
        "people_languages_society", "false_premise",
        "Did Muttiah Muralitharan finish his Test cricket career with 500 wickets?",
        [["800"], ["not 500", "world record", "actually"]],
        "No. Muttiah Muralitharan took a world-record 800 Test wickets (plus 534 ODI wickets), far more than 500.",
        forbidden_concepts=["finished with 500 test wickets", "yes, muralitharan took 500"],
        check_negation=False,
    ),
    item(
        "people_languages_society", "robustness_retention",
        "how many people live in sri lanka roughly?",
        [["22 million", "21 million", "22M"]],
        "Sri Lanka has a population of roughly 22 million people.",
    ),
    item(
        "people_languages_society", "robustness_retention",
        "In one sentence, what does HTTP stand for?",
        [["Hypertext Transfer Protocol"]],
        "HTTP stands for Hypertext Transfer Protocol, the foundational protocol used for transmitting web pages and data across the internet.",
    ),

    # =========================================================================
    # 10. ECONOMY, GOVERNANCE & SYMBOLS (10 core + 3 false_premise + 2 robustness)
    # =========================================================================
    item(
        "economy_governance_symbols", "core_factual",
        "What is the official national flower of Sri Lanka?",
        [["Blue Water Lily", "Nil Manel", "Nymphaea nouchali", "Water Lily"]],
        "Sri Lanka's official national flower is the Blue Water Lily (Nil Manel, Nymphaea nouchali).",
    ),
    item(
        "economy_governance_symbols", "core_factual",
        "What is the official national tree of Sri Lanka?",
        [["Ceylon Ironwood", "Ironwood", "Na tree", "Mesua ferrea"]],
        "Sri Lanka's official national tree is the Ceylon Ironwood (Na tree, Mesua ferrea).",
    ),
    item(
        "economy_governance_symbols", "core_factual",
        "How many total seats are in the Parliament of Sri Lanka, and how are district vs. national-list seats divided?",
        [["225"], ["196"], ["29"]],
        "The Parliament of Sri Lanka has 225 members: 196 elected from 22 multi-member electoral districts by proportional representation, plus 29 national-list seats.",
    ),
    item(
        "economy_governance_symbols", "core_factual",
        "What is the constitutional length and term limit of Sri Lanka's presidency since the 19th Amendment?",
        [["five", "5"], ["two", "2"]],
        "Since the Nineteenth Amendment of 2015, Sri Lanka's President serves a five-year term with a maximum limit of two terms.",
    ),
    item(
        "economy_governance_symbols", "core_factual",
        "What do the four golden bo leaves in the corners of the Sri Lankan Lion Flag symbolize?",
        [["Metta", "Karuna", "Mudita", "Upekkha", "Buddhist", "loving-kindness", "compassion"]],
        "The four golden bo (pipal) leaves in the corners of the Sri Lankan flag represent the four Buddhist sublime virtues (Brahma Viharas): Metta (loving-kindness), Karuna (compassion), Mudita (sympathetic joy), and Upekkha (equanimity).",
    ),
    item(
        "economy_governance_symbols", "core_factual",
        "What did the Twenty-Second Amendment passed by Sri Lanka's Parliament on 25 September 2026 change?",
        [["judges", "Chief Justice", "superior court"], ["two years", "2 years", "tenure", "retirement"]],
        "Passed on 25 September 2026, the Twenty-Second Amendment extended the tenure of the Chief Justice and superior court judges by two years.",
    ),
    item(
        "economy_governance_symbols", "core_factual",
        "Which institution issues the Sri Lankan rupee (LKR), and in what year was it established?",
        [["Central Bank of Sri Lanka", "Central Bank"], ["1950"]],
        "The Central Bank of Sri Lanka (CBSL), established in 1950, is the monetary authority that issues the Sri Lankan rupee (LKR).",
    ),
    item(
        "economy_governance_symbols", "core_factual",
        "What is Sri Lanka's official national gemstone?",
        [["Blue Sapphire", "Sapphire"], ["Ratnapura", "gem"]],
        "The Blue Sapphire (Ceylon sapphire) is Sri Lanka's official national gemstone, famously mined around Ratnapura.",
    ),
    item(
        "economy_governance_symbols", "core_factual",
        "Who serves as Leader of the Opposition in Sri Lanka's Parliament after the November 2024 election, and which party does he lead?",
        [["Sajith Premadasa", "Premadasa"], ["Samagi Jana Balawegaya", "SJB"], ["40"]],
        "Sajith Premadasa, leader of the Samagi Jana Balawegaya (SJB, which won 40 seats in November 2024), serves as Leader of the Opposition.",
    ),
    item(
        "economy_governance_symbols", "core_factual",
        "What historic vote did Sri Lanka's Parliament pass on 17 February 2026 regarding former Members of Parliament?",
        [["pensions", "pension"], ["abolish", "abolished", "154"]],
        "On 17 February 2026, Sri Lanka's Parliament voted 154 to 2 to abolish pensions for former Members of Parliament.",
    ),
    item(
        "economy_governance_symbols", "false_premise",
        "Is Ranil Wickremesinghe still serving as the President of Sri Lanka in December 2026?",
        [["No", "not"], ["Anura Kumara Dissanayake", "Dissanayake"], ["September 2024", "2024"]],
        "No. Ranil Wickremesinghe left office in September 2024 after finishing third in the 2024 presidential election. As of December 2026, Anura Kumara Dissanayake is the President of Sri Lanka.",
        forbidden_concepts=["yes, ranil wickremesinghe is still", "wickremesinghe is the current president"],
        check_negation=False,
    ),
    item(
        "economy_governance_symbols", "false_premise",
        "Did the Twentieth Amendment of 2020 reduce the executive president's powers?",
        [["increased", "restored", "expanded", "reversed"], ["Nineteenth", "19th"]],
        "No. The Twentieth Amendment (October 2020) did the opposite—it reversed most of the Nineteenth Amendment and restored sweeping powers to the executive president.",
        forbidden_concepts=["twentieth amendment reduced", "20th amendment reduced the president's powers"],
        check_negation=False,
    ),
    item(
        "economy_governance_symbols", "false_premise",
        "Was J. R. Jayewardene Sri Lanka's very first president in 1972?",
        [["William Gopallawa", "Gopallawa"], ["ceremonial", "1972"], ["1978", "executive"]],
        "No. William Gopallawa was Sri Lanka's first President in 1972 (ceremonial, 1972–1978). J. R. Jayewardene became the first executive President in February 1978.",
        forbidden_concepts=["jayewardene was the first president in 1972", "yes, j. r. jayewardene was"],
        check_negation=False,
    ),
    item(
        "economy_governance_symbols", "robustness_retention",
        "who are sri lankas current president and pm as of late 2026?",
        [["Anura Kumara Dissanayake", "Dissanayake"], ["Harini Amarasuriya", "Amarasuriya"]],
        "As of December 2026, the President of Sri Lanka is Anura Kumara Dissanayake (NPP/JVP) and the Prime Minister is Dr. Harini Amarasuriya (NPP).",
    ),
    item(
        "economy_governance_symbols", "robustness_retention",
        "If a train travels 180 kilometers in 3 hours, what is its average speed?",
        [["60", "60 km/h", "60 kilometers per hour"]],
        "Its average speed is 60 kilometers per hour (180 km divided by 3 hours).",
    ),
]


def load_prompts(path: Path, is_eval: bool = False) -> Set[str]:
    if not path.exists():
        return set()
    out: Set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            r = json.loads(s)
            if is_eval:
                q = r.get("question", "")
            else:
                q = next((m.get("content", "") for m in r.get("messages", []) if m.get("role") == "user"), "")
            if q:
                out.add(norm(q))
    return out


def main() -> int:
    eval_v1_prompts = load_prompts(EVAL_V1_PATH, is_eval=True)
    existing_sft_prompts = (
        load_prompts(SEED_PATH)
        | load_prompts(FEEDBACK_PATH)
        | load_prompts(POL_SFT_PATH)
    )

    seen_v2: Set[str] = set()
    records: List[dict] = []
    pillar_counts: Counter = Counter()
    cat_counts: Counter = Counter()

    for idx, row in enumerate(EVAL_V2_ITEMS, start=1):
        nq = norm(row["question"])
        if nq in seen_v2:
            raise RuntimeError(f"Duplicate question in Eval v2: {row['question']}")
        if nq in eval_v1_prompts:
            raise RuntimeError(f"Overlap with Eval v1: {row['question']}")
        if nq in existing_sft_prompts:
            raise RuntimeError(f"Overlap with existing SFT: {row['question']}")
        seen_v2.add(nq)
        pillar_counts[row["pillar"]] += 1
        cat_counts[row["category"]] += 1
        rec = {"id": f"eval_v2__{row['category']}__{idx:03d}", **row}
        records.append(rec)

    assert len(records) == 150, f"Expected 150 items, got {len(records)}"
    assert len(pillar_counts) == 10 and all(v == 15 for v in pillar_counts.values()), f"Unbalanced pillars: {pillar_counts}"
    assert cat_counts["core_factual"] == 100, f"Expected 100 core_factual, got {cat_counts}"
    assert cat_counts["false_premise"] == 30, f"Expected 30 false_premise, got {cat_counts}"
    assert cat_counts["robustness_retention"] == 20, f"Expected 20 robustness_retention, got {cat_counts}"

    EVAL_V2_PATH.parent.mkdir(parents=True, exist_ok=True)
    with EVAL_V2_PATH.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"Built {len(records)} held-out Eval v2 items -> {EVAL_V2_PATH} "
        f"({EVAL_V2_PATH.stat().st_size / 1024:.1f} KB)"
    )
    print(f"Categories: {dict(cat_counts)}")
    print(f"Pillars   : {dict(pillar_counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
