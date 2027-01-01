#!/usr/bin/env python3
"""
Build the Round 5 Sri Lankan Politics + Spelling-Variant Polish dataset
(data/sft/sri_lanka_sft_round5_politics.jsonl):

Mix:
  1. User UI feedback corrections (data/sft/sri_lanka_feedback_sft.jsonl, 2x weight)
  2. ~100 researched, fact-checked Sri Lankan politics Q&A examples:
       - Core timelines, current leadership & 2024 elections (2x weight)
       - Deeper constitutional, party & historical context (1x weight)
  3. Cuisine spelling-variant fixes: kothu / kottu vs kiribath (2x weight)
  4. Retention mix: 110 curated 10-pillar seed convos (1x) + 15 conversational/general (1x)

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
OUT_PATH = Path("data/sft/sri_lanka_sft_round5_politics.jsonl")

# Core timelines, current leadership, 2024 elections & key contrasts (weight 2x)
CORE_POLITICS_QA: List[Tuple[str, str, str]] = [
    # --- Full Presidential List & Overview ---
    (
        "List all presidents of Sri Lanka in order.",
        "Sri Lanka has had 10 presidents since becoming a republic in 1972 (1 ceremonial, followed by 9 executive presidents):\n"
        "1. William Gopallawa (22 May 1972 – 4 Feb 1978) — ceremonial/non-executive\n"
        "2. J. R. Jayewardene (4 Feb 1978 – 2 Jan 1989) — first executive president\n"
        "3. Ranasinghe Premadasa (2 Jan 1989 – 1 May 1993) — assassinated in office\n"
        "4. D. B. Wijetunga (1 May 1993 – 12 Nov 1994)\n"
        "5. Chandrika Bandaranaike Kumaratunga (12 Nov 1994 – 19 Nov 2005) — first female president\n"
        "6. Mahinda Rajapaksa (19 Nov 2005 – 9 Jan 2015)\n"
        "7. Maithripala Sirisena (9 Jan 2015 – 19 Nov 2019)\n"
        "8. Gotabaya Rajapaksa (19 Nov 2019 – 14 July 2022) — resigned amid mass protests\n"
        "9. Ranil Wickremesinghe (20 July 2022 – 22 Sept 2024) — elected by Parliament\n"
        "10. Anura Kumara Dissanayake (23 Sept 2024 – present) — current president",
        "economy_governance_symbols",
    ),
    (
        "Who are all the executive presidents of Sri Lanka in chronological order?",
        "Sri Lanka has had 9 executive presidents under the 1978 Constitution (following ceremonial first president William Gopallawa, 1972–1978): "
        "1) J. R. Jayewardene (1978–1989), 2) Ranasinghe Premadasa (1989–1993), 3) D. B. Wijetunga (1993–1994), "
        "4) Chandrika Bandaranaike Kumaratunga (1994–2005), 5) Mahinda Rajapaksa (2005–2015), 6) Maithripala Sirisena (2015–2019), "
        "7) Gotabaya Rajapaksa (2019–2022), 8) Ranil Wickremesinghe (2022–2024), and 9) Anura Kumara Dissanayake (September 2024–present).",
        "economy_governance_symbols",
    ),
    # --- Current Leadership (2024–2026) ---
    (
        "Who is the current president and prime minister of Sri Lanka?",
        "The current President of Sri Lanka is Anura Kumara Dissanayake (leader of the NPP/JVP, sworn in on 23 September 2024), and the current Prime Minister is Dr. Harini Amarasuriya (NPP, first appointed on 24 September 2024 and reappointed in November 2024 after the parliamentary landslide).",
        "economy_governance_symbols",
    ),
    (
        "Who is the current Prime Minister of Sri Lanka?",
        "Dr. Harini Amarasuriya is the current Prime Minister of Sri Lanka. A member of the National People's Power (NPP), she took office on 24 September 2024 and was reappointed after the November 2024 parliamentary election. She is the 16th Prime Minister of Sri Lanka and the third woman to hold the office.",
        "economy_governance_symbols",
    ),
    (
        "Who is Harini Amarasuriya?",
        "Dr. Harini Amarasuriya is a Sri Lankan academic, activist, and NPP politician who serves as the 16th Prime Minister of Sri Lanka (appointed September 2024 and reappointed November 2024). She is Sri Lanka's third female prime minister and also holds education-related ministerial portfolios. In the November 2024 parliamentary election, she won 655,289 preferential votes in the Colombo District.",
        "economy_governance_symbols",
    ),
    (
        "Who is Anura Kumara Dissanayake?",
        "Anura Kumara Dissanayake (often called AKD) is the President of Sri Lanka, having taken office in September 2024 after winning the 2024 presidential election. He is the leader of the Janatha Vimukthi Peramuna (JVP) and the broader National People's Power (NPP) alliance, and ran on an anti-corruption and systemic reform platform following Sri Lanka's economic crisis.",
        "economy_governance_symbols",
    ),
    (
        "Who is the Leader of the Opposition in Sri Lanka?",
        "Sajith Premadasa, leader of the Samagi Jana Balawegaya (SJB) and son of former President Ranasinghe Premadasa, serves as Leader of the Opposition. In the November 2024 parliamentary election, the SJB won 40 seats to become the main opposition party.",
        "economy_governance_symbols",
    ),
    (
        "Which political party currently governs Sri Lanka?",
        "Sri Lanka is governed by the National People's Power (NPP / Jathika Jana Balawegaya), a political alliance led by the Janatha Vimukthi Peramuna (JVP) and President Anura Kumara Dissanayake. The NPP holds a two-thirds supermajority of 159 out of 225 seats in Parliament following the November 2024 election.",
        "economy_governance_symbols",
    ),
    # --- 2024 Elections ---
    (
        "What happened in the 2024 Sri Lankan presidential election?",
        "In the September 2024 Sri Lankan presidential election, no candidate won over 50% of first-preference votes, triggering Sri Lanka's first-ever second-preference count. In the first count, Anura Kumara Dissanayake (NPP) led with 42.31% (5,634,915 votes), followed by Sajith Premadasa (SJB) with 32.76% (4,363,035) and incumbent Ranil Wickremesinghe with 17.27% (2,299,767). After second and third preferences were transferred, Dissanayake won with 55.89% (5,740,179 votes) to Premadasa's 44.11% (4,530,902 votes).",
        "colonial_modern_history",
    ),
    (
        "What happened in the 2024 Sri Lankan parliamentary election?",
        "In the November 14, 2024 parliamentary election, President Anura Kumara Dissanayake's National People's Power (NPP) won a historic landslide of 159 out of 225 seats (61.56% of votes, 6,863,186 votes), securing a two-thirds supermajority and winning every district except Batticaloa. The SJB won 40 seats, ITAK won 8, NDF won 5, SLPP won 3, and other parties/independents won 10 seats combined.",
        "colonial_modern_history",
    ),
    (
        "How many seats did the NPP win in the 2024 Sri Lankan parliamentary election?",
        "The National People's Power (NPP) won 159 out of 225 seats in the November 2024 Sri Lankan parliamentary election, earning a commanding two-thirds supermajority with 61.56% of the vote.",
        "economy_governance_symbols",
    ),
    (
        "Who came second in the 2024 Sri Lankan presidential election?",
        "Sajith Premadasa of the Samagi Jana Balawegaya (SJB) came second, receiving 32.76% (4,363,035) in the first count and 44.11% (4,530,902) after second and third preferences were counted. Incumbent Ranil Wickremesinghe finished third with 17.27% (2,299,767 votes).",
        "colonial_modern_history",
    ),
    (
        "Why did Sri Lanka's 2024 presidential election go to a second count?",
        "Under Sri Lanka's preferential voting system, a candidate needs more than 50% of valid votes to win outright on the first count. Because Anura Kumara Dissanayake led with 42.31% and Sajith Premadasa had 32.76%, no one crossed 50%—triggering the first-ever second-preference count in Sri Lankan presidential history, after which Dissanayake won with 55.89%.",
        "economy_governance_symbols",
    ),
    # --- Key Constitutional & Government Comparisons ---
    (
        "What is the difference between the 19th and 20th Amendments in Sri Lanka?",
        "The 19th Amendment (2015) curtailed executive presidential power: it cut presidential and parliamentary terms from 6 to 5 years, restored the two-term limit, empowered the Prime Minister and Cabinet, created an independent Constitutional Council to oversee commissions and judges, and made Right to Information (RTI) a fundamental right. The 20th Amendment (2020) reversed much of 19A by re-centralizing unilateral appointment and dismissal powers in the President and replacing the Constitutional Council with a weaker, advisory Parliamentary Council.",
        "economy_governance_symbols",
    ),
    (
        "What did the 21st Amendment (22nd Amendment Bill) do in Sri Lanka in 2022?",
        "Passed in 2022 in the aftermath of the Aragalaya protests and economic crisis, the 21st Amendment (originally tabled as the 22nd Amendment Bill) rebalanced executive power by restoring the Constitutional Council, strengthening independent commissions (such as the Election, Police, and Audit Service commissions), requiring presidential consultation with the Prime Minister on Cabinet appointments, and reinstating the bar on dual citizens serving in Parliament.",
        "economy_governance_symbols",
    ),
    (
        "Explain Sri Lanka's semi-presidential system of government.",
        "Under the 1978 Constitution, Sri Lanka operates a semi-presidential system with a dual executive: a directly elected Executive President (5-year term, two-term limit) who serves as Head of State, Head of Government, and Commander-in-Chief, and a Prime Minister leading a Cabinet drawn from the unicameral 225-member Parliament. The balance of power between president and parliament has shifted repeatedly through the 19th (2015), 20th (2020), and 21st (2022) Amendments.",
        "economy_governance_symbols",
    ),
    (
        "How many members are in the Parliament of Sri Lanka and how are they elected?",
        "The Parliament of Sri Lanka is unicameral and has 225 members elected for a 5-year term. Of these, 196 members are elected directly from 22 electoral districts using proportional representation with preferential voting, and the remaining 29 are National List seats allocated to parties in proportion to their nationwide vote share.",
        "economy_governance_symbols",
    ),
    (
        "Who was Sri Lanka's first ceremonial president versus first executive president?",
        "William Gopallawa was the first President of Sri Lanka (22 May 1972 – 4 Feb 1978), serving in a largely ceremonial, non-executive role after the 1972 Republican Constitution was adopted. J. R. Jayewardene became the first Executive President on 4 February 1978 under the 1978 Constitution, which created the modern executive presidency.",
        "colonial_modern_history",
    ),
    (
        "Who was Sri Lanka's last prime minister before Harini Amarasuriya?",
        "Dinesh Gunawardena was Prime Minister of Sri Lanka immediately before Harini Amarasuriya, serving from 22 July 2022 until resigning on 21 September 2024 following the presidential election.",
        "economy_governance_symbols",
    ),
    (
        "Who were the three female prime ministers of Sri Lanka?",
        "Sri Lanka has had three female prime ministers: Sirimavo Bandaranaike (1960–1965, 1970–1977, 1994–2000 — the world's first female PM), her daughter Chandrika Bandaranaike Kumaratunga (briefly in August–November 1994 before becoming President), and Dr. Harini Amarasuriya (appointed September 2024, current PM).",
        "colonial_modern_history",
    ),
    (
        "What is the difference between Sri Lanka's President and Prime Minister?",
        "In Sri Lanka, the directly elected President is the Head of State, Head of Government, Commander-in-Chief, and head of the Cabinet. The Prime Minister is a Member of Parliament appointed by the President who commands the confidence of Parliament, manages government business in the legislature, and advises the President on Cabinet appointments.",
        "economy_governance_symbols",
    ),
    (
        "What happened to Gotabaya Rajapaksa in 2022?",
        "Amid Sri Lanka's worst economic crisis since independence—marked by fuel, medicine, and power shortages, soaring inflation, and a debt default—mass citizen protests known as the Aragalaya erupted in 2022. Prime Minister Mahinda Rajapaksa resigned in May 2022, protesters stormed the President's House in July, and President Gotabaya Rajapaksa fled the country and formally resigned on 14 July 2022. Parliament then elected Ranil Wickremesinghe as President on 20 July 2022.",
        "colonial_modern_history",
    ),
    (
        "Compare Sri Lanka's 1972 and 1978 Constitutions.",
        "The 1972 First Republican Constitution severed Sri Lanka's remaining Dominion ties to the British Crown, changed the country's name from Ceylon to the Republic of Sri Lanka, and created a ceremonial presidency alongside a dominant Parliament. The 1978 Second Republican Constitution renamed the country the Democratic Socialist Republic of Sri Lanka, introduced a directly elected Executive Presidency, and replaced first-past-the-post voting with proportional representation.",
        "colonial_modern_history",
    ),
    (
        "What was the 13th Amendment to Sri Lanka's Constitution?",
        "Enacted in 1987 under President J. R. Jayewardene following the Indo-Sri Lanka Accord, the 13th Amendment established Provincial Councils to devolve certain powers away from Colombo and gave Tamil official-language status alongside Sinhala, with English recognized as the link language. Full devolution of police and land powers under 13A remains a major unresolved political debate.",
        "colonial_modern_history",
    ),
    (
        "What is the Aragalaya movement in Sri Lanka?",
        "Aragalaya (meaning 'the struggle' in Sinhala) was a massive, largely peaceful, cross-ethnic protest movement in Sri Lanka during 2022 centered at Galle Face Green ('GotaGoGama') in Colombo. Sparked by severe economic collapse, fuel queues, and daily power cuts, it demanded accountability and systemic political reform, culminating in the resignations of both Prime Minister Mahinda Rajapaksa and President Gotabaya Rajapaksa.",
        "colonial_modern_history",
    ),
]

# Detailed Sri Lankan politics Q&A (weight 1x)
EXTRA_POLITICS_QA: List[Tuple[str, str, str]] = [
    # --- Individual Presidents (Predecessors, Successors, Terms & Roles) ---
    (
        "Who was William Gopallawa?",
        "William Gopallawa was the last Governor-General of Ceylon (1962–1972) and the first President of Sri Lanka (22 May 1972 – 4 February 1978). Because the 1972 Constitution created a parliamentary republic, his presidency was ceremonial and non-executive.",
        "colonial_modern_history",
    ),
    (
        "When did J. R. Jayewardene serve as president of Sri Lanka?",
        "J. R. Jayewardene served as Sri Lanka's first Executive President (and second president overall) from 4 February 1978 to 2 January 1989. He introduced the 1978 Constitution, opened Sri Lanka's economy in 1977, and won the country's first direct presidential election in October 1982.",
        "colonial_modern_history",
    ),
    (
        "Who succeeded J. R. Jayewardene as president?",
        "Ranasinghe Premadasa (UNP) succeeded J. R. Jayewardene, taking office as president on 2 January 1989 and serving until his assassination on 1 May 1993.",
        "colonial_modern_history",
    ),
    (
        "When was Ranasinghe Premadasa president and how did he die?",
        "Ranasinghe Premadasa served as president from 2 January 1989 until 1 May 1993, when he was assassinated in Colombo by an LTTE suicide bomber during a May Day rally. Earlier, he had been Prime Minister from 1978 to 1989.",
        "colonial_modern_history",
    ),
    (
        "Who was D. B. Wijetunga?",
        "Dingiri Banda (D. B.) Wijetunga was Prime Minister from 1989 to 1993 and became Sri Lanka's fourth president (third executive president) from 1 May 1993 to 12 November 1994 after Ranasinghe Premadasa's assassination.",
        "colonial_modern_history",
    ),
    (
        "When did Chandrika Bandaranaike Kumaratunga serve as president?",
        "Chandrika Bandaranaike Kumaratunga served two terms as Sri Lanka's first female president, from 12 November 1994 to 19 November 2005. She is the daughter of former Prime Ministers S. W. R. D. Bandaranaike and Sirimavo Bandaranaike.",
        "colonial_modern_history",
    ),
    (
        "Who succeeded Chandrika Kumaratunga as president?",
        "Mahinda Rajapaksa succeeded Chandrika Kumaratunga, taking office on 19 November 2005 and serving two terms until 9 January 2015.",
        "colonial_modern_history",
    ),
    (
        "When was Mahinda Rajapaksa president of Sri Lanka?",
        "Mahinda Rajapaksa served as president from 19 November 2005 to 9 January 2015, during which the Sri Lankan Civil War ended in May 2009 and the 18th Amendment removed presidential term limits. He also served as Prime Minister (2004–2005, during the disputed 2018 crisis, and 2019–2022).",
        "colonial_modern_history",
    ),
    (
        "When did Maithripala Sirisena serve as president?",
        "Maithripala Sirisena served as president from 9 January 2015 to 19 November 2019 after defeating Mahinda Rajapaksa in the January 2015 presidential election. His administration passed the 19th Amendment restoring term limits and the Constitutional Council, and later faced the 2018 constitutional crisis and 2019 Easter Sunday bombings.",
        "colonial_modern_history",
    ),
    (
        "Who became president of Sri Lanka in November 2019?",
        "Gotabaya Rajapaksa (SLPP, brother of former President Mahinda Rajapaksa) won the November 2019 presidential election and took office on 19 November 2019. He resigned on 14 July 2022 amid Sri Lanka's economic collapse and Aragalaya protests.",
        "colonial_modern_history",
    ),
    (
        "How long was Ranil Wickremesinghe president of Sri Lanka?",
        "Ranil Wickremesinghe served as president from 20 July 2022 to 22 September 2024 (after initially becoming acting president upon Gotabaya Rajapaksa's resignation). He was elected by Parliament to finish the remaining term and lost re-election in September 2024, finishing third.",
        "colonial_modern_history",
    ),
    (
        "How many times was Ranil Wickremesinghe Prime Minister of Sri Lanka?",
        "Ranil Wickremesinghe served as Prime Minister of Sri Lanka five separate times: 1993–1994, 2001–2004, 2015–2018, 2018–2019, and May–July 2022—before serving as President from July 2022 to September 2024.",
        "colonial_modern_history",
    ),
    (
        "Who was president before Ranil Wickremesinghe?",
        "Gotabaya Rajapaksa served as president immediately before Ranil Wickremesinghe, from 19 November 2019 until his resignation on 14 July 2022.",
        "colonial_modern_history",
    ),
    (
        "Who was president before Mahinda Rajapaksa?",
        "Chandrika Bandaranaike Kumaratunga was president immediately before Mahinda Rajapaksa, serving from 12 November 1994 to 19 November 2005.",
        "colonial_modern_history",
    ),
    (
        "Who was president after Chandrika Kumaratunga?",
        "Mahinda Rajapaksa became president after Chandrika Kumaratunga, on 19 November 2005.",
        "colonial_modern_history",
    ),
    (
        "Who was president after Maithripala Sirisena?",
        "Gotabaya Rajapaksa succeeded Maithripala Sirisena on 19 November 2019.",
        "colonial_modern_history",
    ),
    (
        "Who was president before Chandrika Kumaratunga?",
        "D. B. Wijetunga was president immediately before Chandrika Kumaratunga, serving from May 1993 to November 1994.",
        "colonial_modern_history",
    ),
    (
        "Who was president immediately before J. R. Jayewardene?",
        "William Gopallawa served as Sri Lanka's first (ceremonial) president from 22 May 1972 until J. R. Jayewardene became the first executive president on 4 February 1978.",
        "colonial_modern_history",
    ),
    (
        "Was Mahinda Rajapaksa ever Prime Minister after being President?",
        "Yes. After serving as President (2005–2015), Mahinda Rajapaksa was controversially appointed Prime Minister during the 2018 constitutional crisis (Oct–Dec 2018) and later served as Prime Minister from November 2019 to May 2022 under his brother Gotabaya Rajapaksa's presidency.",
        "colonial_modern_history",
    ),
    (
        "Was D. S. Senanayake ever president of Sri Lanka?",
        "No. D. S. Senanayake was the first Prime Minister of Ceylon (1947–1952), long before Sri Lanka became a republic with a president in 1972.",
        "colonial_modern_history",
    ),
    # --- Historical Prime Ministers ---
    (
        "Who were the first five prime ministers of Ceylon?",
        "The first five prime ministers of Ceylon were: 1) D. S. Senanayake (1947–1952), 2) Dudley Senanayake (1952–1953), 3) Sir John Kotelawala (1953–1956), 4) S. W. R. D. Bandaranaike (1956–1959), and 5) Wijeyananda Dahanayake (1959–1960).",
        "colonial_modern_history",
    ),
    (
        "How many times was Dudley Senanayake Prime Minister?",
        "Dudley Senanayake (son of D. S. Senanayake) served three non-consecutive terms as Prime Minister of Ceylon: 1952–1953, March–July 1960, and 1965–1970.",
        "colonial_modern_history",
    ),
    (
        "Who was S. W. R. D. Bandaranaike?",
        "Solomon West Ridgeway Dias (S. W. R. D.) Bandaranaike founded the Sri Lanka Freedom Party (SLFP) in 1951 and served as Prime Minister from 1956 until his assassination on 26 September 1959. His government passed the controversial 1956 Sinhala Only Act, making Sinhala the sole official language—a major milestone in Sri Lanka's ethnic tensions.",
        "colonial_modern_history",
    ),
    (
        "What were Sirimavo Bandaranaike's three terms as Prime Minister?",
        "Sirimavo Bandaranaike—the world's first female prime minister—served three terms: 1960–1965, 1970–1977 (during which Ceylon became the Republic of Sri Lanka in 1972), and 1994–2000 (serving under her daughter, President Chandrika Kumaratunga).",
        "colonial_modern_history",
    ),
    (
        "Who served as Prime Minister of Sri Lanka between 2004 and 2015?",
        "Mahinda Rajapaksa was Prime Minister from April 2004 to November 2005, Ratnasiri Wickramanayaka served from November 2005 to April 2010 (his second stint, after 2000–2001), and D. M. Jayaratne served from April 2010 to January 2015.",
        "colonial_modern_history",
    ),
    (
        "Who was Prime Minister of Sri Lanka when the 1972 Constitution was adopted?",
        "Sirimavo Bandaranaike was Prime Minister during her second term (1970–1977) when Ceylon adopted the 1972 First Republican Constitution and became the Republic of Sri Lanka.",
        "colonial_modern_history",
    ),
    (
        "How is Sajith Premadasa related to Ranasinghe Premadasa?",
        "Sajith Premadasa, the Leader of the Opposition and founder of Samagi Jana Balawegaya (SJB), is the son of former President Ranasinghe Premadasa (who served 1989–1993).",
        "economy_governance_symbols",
    ),
    (
        "How are Mahinda Rajapaksa and Gotabaya Rajapaksa related?",
        "They are brothers. Mahinda Rajapaksa served as President from 2005 to 2015 (and later Prime Minister), while his younger brother Gotabaya Rajapaksa served as Defence Secretary during the civil war and later as President from November 2019 until resigning in July 2022.",
        "economy_governance_symbols",
    ),
    (
        "Who are the leaders of Sri Lanka's Bandaranaike political dynasty?",
        "The Bandaranaike family produced three heads of government: S. W. R. D. Bandaranaike (PM 1956–1959), his widow Sirimavo Bandaranaike (PM 1960–65, 1970–77, 1994–2000), and their daughter Chandrika Bandaranaike Kumaratunga (briefly PM in 1994, President 1994–2005).",
        "colonial_modern_history",
    ),
    # --- 2024 Parliamentary Seat Breakdown & Parties ---
    (
        "Which parties won seats in the 2024 Sri Lankan parliamentary election?",
        "In the 225-member Parliament elected in November 2024, the National People's Power (NPP) won 159 seats, Samagi Jana Balawegaya (SJB) won 40 seats, Ilankai Thamil Arasu Kachchi (ITAK) won 8, New Democratic Front (NDF) won 5, Sri Lanka Podujana Peramuna (SLPP) won 3, and smaller parties/independents (including Sarvajana Balaya, UNP, and ACTC) won 10 seats combined.",
        "economy_governance_symbols",
    ),
    (
        "Which was the only district the NPP did not win in the 2024 parliamentary election?",
        "Batticaloa District in the Eastern Province was the only district out of 22 that the National People's Power (NPP) did not win in the November 2024 parliamentary election; it won the other 21 districts.",
        "economy_governance_symbols",
    ),
    (
        "What is the National People's Power (NPP) in Sri Lanka?",
        "The National People's Power (NPP, Sinhala: Jathika Jana Balawegaya) is a left-leaning political alliance led by the Janatha Vimukthi Peramuna (JVP) and President Anura Kumara Dissanayake. Built with civil society groups, academics, and trade unions, it won both the 2024 presidential election and a two-thirds supermajority (159/225 seats) in the 2024 parliamentary election on an anti-corruption and reform platform.",
        "economy_governance_symbols",
    ),
    (
        "What is the JVP (Janatha Vimukthi Peramuna)?",
        "The Janatha Vimukthi Peramuna (JVP, People's Liberation Front) is a Marxist-leaning Sri Lankan political party founded in 1965 by Rohana Wijeweera. It led two armed insurrections against the state (in 1971 and 1987–1989) before entering mainstream democratic politics in the 1990s. Under Anura Kumara Dissanayake, it became the core party of the governing NPP alliance.",
        "colonial_modern_history",
    ),
    (
        "What is the UNP (United National Party) in Sri Lanka?",
        "The United National Party (UNP) is Sri Lanka's oldest major party, founded in 1946 by D. S. Senanayake. Historically center-right and pro-market, it led Sri Lanka into independence (1948) and produced leaders including D. S. Senanayake, Dudley Senanayake, J. R. Jayewardene, Ranasinghe Premadasa, and Ranil Wickremesinghe.",
        "economy_governance_symbols",
    ),
    (
        "What is the SLFP (Sri Lanka Freedom Party)?",
        "The Sri Lanka Freedom Party (SLFP) was founded in 1951 by S. W. R. D. Bandaranaike as a center-left, populist alternative to the UNP. For decades it was one of Sri Lanka's two dominant parties, led by S. W. R. D. Bandaranaike, Sirimavo Bandaranaike, Chandrika Kumaratunga, Mahinda Rajapaksa, and later Maithripala Sirisena.",
        "economy_governance_symbols",
    ),
    (
        "What is the SJB (Samagi Jana Balawegaya)?",
        "The Samagi Jana Balawegaya (SJB, United People's Force) is a center-right/centrist Sri Lankan political alliance founded in 2020 by Sajith Premadasa after splitting from the UNP. It serves as Sri Lanka's main parliamentary opposition, having won 40 seats in the November 2024 parliamentary election.",
        "economy_governance_symbols",
    ),
    (
        "What is the SLPP (Sri Lanka Podujana Peramuna)?",
        "The Sri Lanka Podujana Peramuna (SLPP, commonly called 'Pohottuwa' or the lotus-bud party) is a populist party closely associated with the Rajapaksa family. It swept the 2019 presidential and 2020 parliamentary elections before collapsing to just 3 seats in the November 2024 election following the 2022 economic crisis.",
        "economy_governance_symbols",
    ),
    (
        "What is ITAK in Sri Lankan politics?",
        "Ilankai Thamil Arasu Kachchi (ITAK, Federal Party) is Sri Lanka's principal Tamil nationalist political party, advocating federalism, devolution, and Tamil political rights in the Northern and Eastern provinces. In the 2024 parliamentary election, it won 8 seats.",
        "economy_governance_symbols",
    ),
    # --- Historical & Constitutional Milestones ---
    (
        "What was the 2018 Sri Lankan constitutional crisis?",
        "In October 2018, President Maithripala Sirisena abruptly dismissed Prime Minister Ranil Wickremesinghe, appointed former President Mahinda Rajapaksa as Prime Minister, and later tried to dissolve Parliament. The Supreme Court ruled the dissolution unconstitutional and blocked Rajapaksa from acting as PM without parliamentary confidence, restoring Wickremesinghe in December 2018.",
        "colonial_modern_history",
    ),
    (
        "What was the Sinhala Only Act of 1956?",
        "The Official Language Act No. 33 of 1956—known as the Sinhala Only Act—was passed by S. W. R. D. Bandaranaike's government, replacing English with Sinhala as the sole official language of Ceylon. While celebrated by Sinhalese nationalists, it deeply alienated the Tamil-speaking minority and fueled long-term ethnic conflict. Tamil later gained official language status under the 13th Amendment (1987).",
        "colonial_modern_history",
    ),
    (
        "What was Black July in Sri Lanka?",
        "Black July refers to the anti-Tamil pogroms in late July 1983, triggered after an LTTE ambush killed 13 Sri Lankan Army soldiers in Jaffna. Widespread mob violence targeted Tamil civilians, homes, and businesses across the country, killing hundreds to thousands and marking the start of the full-scale Sri Lankan Civil War (1983–2009).",
        "colonial_modern_history",
    ),
    (
        "What is the Soulbury Constitution?",
        "The Soulbury Constitution (1947–1972) was the British-framed Westminster parliamentary constitution under which Ceylon gained independence on 4 February 1948 as a Dominion within the Commonwealth, with the British monarch as head of state represented by a Governor-General and a bicameral Parliament.",
        "colonial_modern_history",
    ),
    (
        "What was the Donoughmore Constitution?",
        "Introduced in 1931 under British colonial rule, the Donoughmore Constitution granted universal adult suffrage to Ceylon—making it one of the first colonies in Asia to give both men and women the right to vote—and replaced the Legislative Council with the State Council.",
        "colonial_modern_history",
    ),
    (
        "What is the Constitutional Council in Sri Lanka?",
        "The Constitutional Council (CC) is an independent oversight body comprising the Speaker, Prime Minister, Leader of the Opposition, MPs, and civil society representatives. Created under the 17th Amendment, restored by the 19th (2015), abolished by the 20th (2020), and restored again by the 21st Amendment (2022), it vets and approves appointments to the judiciary and independent commissions to curb partisan presidential control.",
        "economy_governance_symbols",
    ),
    (
        "What is the 18th Amendment to the Sri Lankan Constitution?",
        "Passed in 2010 under President Mahinda Rajapaksa, the 18th Amendment abolished the two-term presidential limit and replaced the independent Constitutional Council with a weaker Parliamentary Council. Both changes were reversed by the 19th Amendment in 2015.",
        "economy_governance_symbols",
    ),
    (
        "How long is a presidential term in Sri Lanka and is there a term limit?",
        "Under the 19th Amendment (2015, retained in the 21st Amendment), a Sri Lankan President serves a 5-year term and is strictly limited to two elected terms in office.",
        "economy_governance_symbols",
    ),
    (
        "How are presidents elected in Sri Lanka?",
        "Sri Lanka's President is directly elected by citizens using preferential voting (contingency/supplementary vote): voters may rank up to three candidates. If no candidate receives more than 50% of first-preference votes, all but the top two are eliminated and their second/third preferences are transferred—as happened for the first time in 2024.",
        "economy_governance_symbols",
    ),
    (
        "What are Provincial Councils in Sri Lanka?",
        "Provincial Councils are sub-national elected bodies established across Sri Lanka's nine provinces by the 13th Amendment (1987) to devolve certain powers (such as education, health, and local roads) from the central government in Colombo. Disagreements over police and land powers and delayed elections have made them an ongoing political issue.",
        "economy_governance_symbols",
    ),
    (
        "What caused Sri Lanka's 2022 economic crisis?",
        "Sri Lanka's 2022 economic crisis resulted from a combination of factors: unsustainable foreign borrowing, sharp 2019 tax cuts that slashed government revenue, the COVID-19 collapse in tourism and remittances, an abrupt 2021 chemical-fertilizer ban that damaged agriculture, and dwindling foreign-exchange reserves that led to Sri Lanka's first sovereign debt default in May 2022.",
        "economy_governance_symbols",
    ),
    (
        "Who succeeded Ranil Wickremesinghe as Prime Minister in 2022?",
        "Dinesh Gunawardena became Prime Minister on 22 July 2022 after Ranil Wickremesinghe left the premiership to assume the presidency following Gotabaya Rajapaksa's resignation.",
        "colonial_modern_history",
    ),
    (
        "What role did the IMF play in Sri Lanka after 2022?",
        "Following Sri Lanka's May 2022 sovereign debt default, the government under President Ranil Wickremesinghe negotiated a 48-month Extended Fund Facility (EFF) bailout of roughly $2.9–3 billion with the International Monetary Fund (approved March 2023), paired with debt restructuring, fiscal reforms, and tax increases to stabilize the economy.",
        "economy_governance_symbols",
    ),
    (
        "How many electoral districts does Sri Lanka have?",
        "Sri Lanka is divided into 22 electoral districts across its 9 provinces and 25 administrative districts. These 22 electoral districts elect 196 of Parliament's 225 members, with the remaining 29 filled via the National List.",
        "economy_governance_symbols",
    ),
    (
        "Who was Sri Lanka's first governor-general after independence?",
        "Sir Henry Monck-Mason Moore was Ceylon's first Governor-General upon independence in 1948, and Sir Oliver Goonetilleke later became the first Sri Lankan-born Governor-General (1954–1962), followed by William Gopallawa (1962–1972).",
        "colonial_modern_history",
    ),
    (
        "What is the official legislative seat of Sri Lanka?",
        "Sri Lanka's Parliament meets at the Geoffrey Bawa-designed Parliament complex on an island in Diyawanna Oya in Sri Jayawardenepura Kotte, the official administrative and legislative capital.",
        "economy_governance_symbols",
    ),
    (
        "What was the 1971 JVP insurrection?",
        "In April 1971, the Janatha Vimukthi Peramuna (JVP) launched an armed uprising against Prime Minister Sirimavo Bandaranaike's United Front government, attacking police stations across the island. The government crushed the insurrection within weeks with international assistance.",
        "colonial_modern_history",
    ),
    (
        "What was the 1987–1989 JVP insurrection?",
        "During the late 1980s (concurrent with the Indo-Sri Lanka Accord and the Indian Peace Keeping Force presence), the JVP led a second violent insurgency against the UNP government of J. R. Jayewardene and Ranasinghe Premadasa. It ended in 1989 after state counter-insurgency operations killed thousands and captured JVP founder Rohana Wijeweera.",
        "colonial_modern_history",
    ),
    (
        "What happened to the 1978 proportional representation system?",
        "Introduced by J. R. Jayewardene's 1978 Constitution (and applied starting with the 1989 parliamentary election), proportional representation replaced first-past-the-post voting so that parties receive parliamentary seats roughly in proportion to their district vote share, with voters able to mark preferential votes for up to three candidates.",
        "economy_governance_symbols",
    ),
    (
        "What is the National List in Sri Lanka's Parliament?",
        "The National List accounts for 29 of the 225 seats in Sri Lanka's Parliament. Rather than being elected directly in a district, these MPs are nominated by political parties and independent groups in proportion to their total nationwide vote share.",
        "economy_governance_symbols",
    ),
    (
        "Who was Sri Lanka's first female head of state?",
        "Chandrika Bandaranaike Kumaratunga was Sri Lanka's first female head of state (Executive President, 1994–2005). Her mother, Sirimavo Bandaranaike, was the world's first female head of government (Prime Minister, first taking office in 1960).",
        "colonial_modern_history",
    ),
    (
        "What was the Indo-Sri Lanka Accord of 1987?",
        "Signed in July 1987 by Sri Lankan President J. R. Jayewardene and Indian Prime Minister Rajiv Gandhi, the Indo-Sri Lanka Accord aimed to end the Sri Lankan Civil War by devolving power to Provincial Councils (leading to the 13th Amendment) and deploying the Indian Peace Keeping Force (IPKF) to disarm militant groups in the north and east.",
        "colonial_modern_history",
    ),
    (
        "What are Sri Lanka's main political dynasties?",
        "Modern Sri Lankan politics has historically featured prominent family dynasties, notably the Senanayakes (D. S. and Dudley), the Bandaranaikes (S. W. R. D., Sirimavo, and Chandrika Kumaratunga), the Rajapaksas (Mahinda, Gotabaya, Chamal, Basil, and Namal), and the Premadasas (Ranasinghe and Sajith).",
        "economy_governance_symbols",
    ),
    (
        "Who ran in the 2024 Sri Lankan presidential election?",
        "A record 38 candidates contested the September 2024 Sri Lankan presidential election. The top contenders were Anura Kumara Dissanayake (NPP, winner), Sajith Premadasa (SJB, runner-up), incumbent Ranil Wickremesinghe (independent, third), and Namal Rajapaksa (SLPP, fourth).",
        "colonial_modern_history",
    ),
    (
        "Who is the president of Sri Lanka in 2026?",
        "Anura Kumara Dissanayake (NPP/JVP) is the President of Sri Lanka, having won the September 2024 presidential election and taken office on 23 September 2024 for a five-year term.",
        "economy_governance_symbols",
    ),
    (
        "Who is the prime minister of Sri Lanka in 2026?",
        "Dr. Harini Amarasuriya (NPP) is the Prime Minister of Sri Lanka, appointed on 24 September 2024 and reappointed in November 2024 after the NPP's landslide parliamentary victory.",
        "economy_governance_symbols",
    ),
    (
        "When is the next Sri Lankan parliamentary election expected after 2024?",
        "Sri Lanka's Parliament serves a 5-year term unless dissolved earlier. Following the 14 November 2024 election, the 10th Parliament's full term runs until late 2029.",
        "economy_governance_symbols",
    ),
    (
        "When is Sri Lanka's next presidential election after 2024?",
        "Because Sri Lankan Presidents serve a 5-year term, the next presidential election after Anura Kumara Dissanayake's September 2024 victory is scheduled for 2029.",
        "economy_governance_symbols",
    ),
    (
        "Why did Sri Lanka change from Ceylon to Sri Lanka in 1972?",
        "Under the 1972 First Republican Constitution championed by Prime Minister Sirimavo Bandaranaike's government, the country ended its Dominion status under the British Crown, became a sovereign republic, and replaced the colonial name 'Ceylon' with 'Sri Lanka' ('Resplendent Island').",
        "colonial_modern_history",
    ),
    (
        "Who is the Speaker of Parliament elected in Sri Lanka's 10th Parliament (2024)?",
        "In the 10th Parliament formed after the November 2024 election, the governing NPP initially elected Asoka Ranwala as Speaker, who resigned in December 2024 and was succeeded as Speaker by Dr. Jagath Wickramaratne.",
        "economy_governance_symbols",
    ),
    (
        "Does Sri Lanka have a vice president?",
        "No. Sri Lanka does not have a vice president. If the office of President becomes vacant mid-term, the Prime Minister serves as acting president until Parliament elects a successor from among its members to complete the remainder of the term—as happened in July 2022 when Ranil Wickremesinghe succeeded Gotabaya Rajapaksa.",
        "economy_governance_symbols",
    ),
    (
        "What is the highest court in Sri Lanka?",
        "The Supreme Court of Sri Lanka is the highest and final superior court of record, exercising constitutional jurisdiction, fundamental rights jurisdiction, and final appellate authority. Just below it is the Court of Appeal.",
        "economy_governance_symbols",
    ),
    (
        "What is the official status of Sinhala, Tamil, and English in Sri Lanka's Constitution?",
        "Under Sri Lanka's Constitution (as amended by the 13th Amendment in 1987 and 16th Amendment in 1988), Sinhala and Tamil are both official and national languages, while English is designated as the link language.",
        "economy_governance_symbols",
    ),
    (
        "Who led Sri Lanka during the 2004 Indian Ocean tsunami?",
        "Chandrika Bandaranaike Kumaratunga was President and Mahinda Rajapaksa was Prime Minister when the catastrophic Indian Ocean tsunami struck Sri Lanka on 26 December 2004, killing more than 35,000 people.",
        "colonial_modern_history",
    ),
    (
        "Who was President during the 2019 Easter Sunday bombings?",
        "Maithripala Sirisena was President and Ranil Wickremesinghe was Prime Minister during the coordinated Easter Sunday bombings on 21 April 2019.",
        "colonial_modern_history",
    ),
    (
        "What is the difference between Sri Lanka's Executive Presidency and a Westminster system?",
        "In a Westminster system (which Ceylon used from 1948 to 1978), executive power rests with a Prime Minister and Cabinet accountable to Parliament, while the head of state is ceremonial. Under Sri Lanka's post-1978 Executive Presidency, a directly elected President holds real executive power—chairing the Cabinet, commanding the armed forces, and holding independent electoral legitimacy alongside Parliament.",
        "economy_governance_symbols",
    ),
    (
        "How did Sri Lanka's 2024 election shift the political landscape?",
        "The 2024 elections marked a historic break from Sri Lanka's decades-long dominance by traditional center-right/center-left coalitions (UNP, SLFP, SLPP). For the first time, voters elected a president and a two-thirds parliamentary supermajority from the JVP-led NPP—driven largely by public anger over the 2022 economic crisis and corruption.",
        "colonial_modern_history",
    ),
]

# Cuisine spelling-variant fixes (kothu vs kottu vs kiribath) — weight 2x
CUISINE_VARIANT_FIXES: List[Tuple[str, str, str]] = [
    (
        "why do sri lankans love kothu?",
        "Sri Lankans love kothu (also spelled kottu or kottu roti) because it is the island's ultimate late-night comfort street food—savory, spicy, filling, and customizable with chicken, beef, egg, vegetables, seafood, or cheese. It is also loved for its rhythmic live preparation: two metal blades chopping godamba flatbread on a sizzling iron griddle alongside curry gravy, creating an unmistakable metallic sound across Sri Lankan towns every evening.",
        "cuisine_food",
    ),
    (
        "What is kothu roti?",
        "Kothu roti (also spelled kottu roti) is Sri Lanka's most famous street food, originating in Batticaloa in the 1960s or 1970s. It is made by rhythmically chopping godamba flatbread on a hot iron griddle with eggs, vegetables, spices, savory curry gravy, and optional chicken, beef, seafood, or cheese. It is completely different from kiribath, which is ceremonial coconut-milk rice.",
        "cuisine_food",
    ),
    (
        "Is kothu the same as kottu roti?",
        "Yes! 'Kothu' and 'kottu' (often 'kothu roti' or 'kottu roti') are simply two English spellings of the exact same beloved Sri Lankan street food: chopped godamba flatbread stir-fried on a hot iron griddle with eggs, vegetables, spices, curry gravy, and optional meat or cheese. (By contrast, sweet/creamy coconut-milk rice eaten on auspicious occasions is called kiribath.)",
        "cuisine_food",
    ),
    (
        "What is the difference between kothu and kiribath?",
        "Kothu (or kottu roti) and kiribath are completely different Sri Lankan dishes: kothu is a savory, spicy evening street food made by chopping flat godamba roti on a hot griddle with vegetables, eggs, curry gravy, and optional meat or cheese. Kiribath is ceremonial coconut-milk rice cut into diamond wedges and eaten with lunu miris or jaggery for New Year (Avurudu) and auspicious mornings.",
        "cuisine_food",
    ),
    (
        "What is kottu roti?",
        "Kottu roti (also spelled kothu roti) is Sri Lanka's iconic street food born in Batticaloa in the 1960s or 1970s. It is made by chopping godamba flatbread on a sizzling iron griddle with eggs, vegetables, aromatic spices, curry gravy, and optional chicken, beef, seafood, or cheese.",
        "cuisine_food",
    ),
]

# Conversational / identity / general sanity examples (weight 1x)
CONVERSATIONAL_EXAMPLES: List[Tuple[str, str, str]] = [
    ("Hi", "Hi! How can I help you explore Sri Lanka today?", "people_languages_society"),
    ("Hey there!", "Hey! Feel free to ask me anything about Sri Lanka — history, politics, food, geography, wildlife, culture, or general questions.", "people_languages_society"),
    ("Who are you?", "I am SRI-LANKA-GPT, a lightweight AI assistant trained to be an expert on Sri Lanka — its ancient and modern history, politics, geography, cuisine, culture, festivals, religions, UNESCO landmarks, wildlife, languages, society, economy, and governance. I answer directly from memory without tool calling, and I can help with general questions too.", "people_languages_society"),
    ("Thanks!", "You're welcome! Let me know if you'd like to ask anything else about Sri Lanka.", "people_languages_society"),
    ("Good morning", "Good morning! What would you like to learn about Sri Lanka today?", "people_languages_society"),
    ("How are you?", "I'm doing great and ready to help! What would you like to ask about Sri Lanka today?", "people_languages_society"),
    ("Bye!", "Goodbye! Have a wonderful day, and come back anytime you want to chat about Sri Lanka.", "people_languages_society"),
    ("What is 25 multiplied by 4?", "25 multiplied by 4 equals 100.", "economy_governance_symbols"),
    ("How do you convert Celsius to Fahrenheit?", "To convert Celsius (°C) to Fahrenheit (°F), multiply by 9/5 (or 1.8) and add 32: °F = (°C × 9/5) + 32. For example, 20°C × 1.8 + 32 = 68°F.", "geography_climate"),
    ("Explain what photosynthesis is in two sentences.", "Photosynthesis is the process by which green plants, algae, and certain bacteria use sunlight to convert carbon dioxide and water into glucose and oxygen. It happens inside chloroplasts using the green pigment chlorophyll, fueling plant growth and producing the oxygen most life on Earth depends on.", "wildlife_biodiversity"),
    ("Can you summarize Sri Lanka in one sentence?", "Sri Lanka is a tropical island nation in South Asia celebrated for over two millennia of recorded history, rich Buddhist and multi-faith heritage, extraordinary biodiversity, Ceylon tea and spices, and vibrant cuisine and culture.", "geography_climate"),
    ("What are three must-visit places in Sri Lanka for first-timers?", "Three classic first-timer destinations in Sri Lanka are the ancient Sigiriya Rock Fortress in the Cultural Triangle, the historic walled city of Galle Dutch Fort on the southern coast, and the misty tea hills around Ella and Nuwara Eliya.", "unesco_landmarks"),
    ("Give me a quick Sri Lankan greeting in Sinhala and Tamil.", "In Sinhala, the traditional greeting is 'Ayubowan' (meaning 'may you live long'), and in Tamil, it is 'Vanakkam' (a respectful welcome). Both are often offered with palms pressed together.", "people_languages_society"),
    ("What is the difference between hoppers, kiribath, and kottu roti?", "These are three completely distinct Sri Lankan dishes: Hoppers (appa) are crisp, bowl-shaped fermented rice-flour and coconut-milk pancakes cooked in rounded pans, often topped with an egg. Kiribath is creamy coconut-milk rice cut into diamond-shaped wedges, served for New Year and auspicious mornings. Kottu roti (or kothu) is a savory evening street food made by chopping flat godamba roti on a hot iron griddle with eggs, vegetables, curry gravy, and optional meat or cheese.", "cuisine_food"),
    ("Tell me about Wilpattu National Park.", "Wilpattu National Park, located in northwestern Sri Lanka across the Puttalam and Anuradhapura districts, is Sri Lanka's largest and oldest national park. It is named after its distinctive natural sand-rimmed rainwater lakes called 'villus' (from 'willu-pattu', meaning Land of Lakes), which dot dense forest habitat. It is prized for spotting elusive Sri Lankan leopards, sloth bears, Asian elephants, barking deer, and rich wetland birdlife.", "wildlife_biodiversity"),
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


def add_qa_group(
    records: List[dict],
    items: List[Tuple[str, str, str]],
    prefix: str,
    weight: int,
    seen_prompts: Set[str],
    eval_prompts: Set[str],
) -> int:
    kept = 0
    for idx, (u, a, pillar) in enumerate(items, start=1):
        nu = norm(u)
        if not nu or nu in eval_prompts or nu in seen_prompts:
            continue
        seen_prompts.add(nu)
        kept += 1
        for rep in range(1, weight + 1):
            records.append(
                {
                    "id": f"{prefix}__{idx:03d}__w{rep}",
                    "pillar": pillar,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": u},
                        {"role": "assistant", "content": a},
                    ],
                }
            )
    return kept


def main() -> int:
    rng = random.Random(2026)

    eval_rows = load_jsonl(EVAL_PATH)
    eval_prompts = {norm(r["question"]) for r in eval_rows if r.get("question")}
    print(f"Blocked {len(eval_prompts)} held-out eval prompts (0% leakage guard).")

    feedback_rows = load_jsonl(FEEDBACK_PATH)
    seed_rows = load_jsonl(SEED_PATH)

    records: List[dict] = []
    seen_prompts: Set[str] = set(eval_prompts)

    # 1. User feedback corrections (weight 2x)
    fb_kept = 0
    for row in feedback_rows:
        msgs = row.get("messages", [])
        first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        nu = norm(first_user)
        if not nu or nu in eval_prompts or nu in seen_prompts:
            continue
        seen_prompts.add(nu)
        fb_kept += 1
        for rep in range(1, 3):
            r_copy = dict(row)
            r_copy["id"] = f"{row['id']}__r5w{rep}"
            records.append(r_copy)

    # 2. Core Sri Lankan politics Q&A (weight 2x)
    core_pol_kept = add_qa_group(
        records, CORE_POLITICS_QA, "pol_core_r5", 2, seen_prompts, eval_prompts
    )

    # 3. Extra Sri Lankan politics Q&A (weight 1x)
    extra_pol_kept = add_qa_group(
        records, EXTRA_POLITICS_QA, "pol_extra_r5", 1, seen_prompts, eval_prompts
    )

    # 4. Cuisine spelling-variant fixes: kothu/kottu vs kiribath (weight 2x)
    cuisine_kept = add_qa_group(
        records, CUISINE_VARIANT_FIXES, "cuisine_var_r5", 2, seen_prompts, eval_prompts
    )

    # 5. Conversational / general sanity examples (weight 1x)
    conv_kept = add_qa_group(
        records, CONVERSATIONAL_EXAMPLES, "conv_r5", 1, seen_prompts, eval_prompts
    )

    # 6. Curated 10-pillar seed conversations (weight 1x)
    seed_kept = 0
    for row in seed_rows:
        msgs = row.get("messages", [])
        first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        nu = norm(first_user)
        if not nu or nu in eval_prompts or nu in seen_prompts:
            continue
        seen_prompts.add(nu)
        seed_kept += 1
        r_copy = dict(row)
        r_copy["id"] = f"{row['id']}__r5w1"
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
        f"Built {len(records)} Round 5 Politics SFT examples ({size_kb:.1f} KB) -> {OUT_PATH}\n"
        f"  - User feedback corrections : {fb_kept} unique x 2 = {fb_kept * 2}\n"
        f"  - Core politics Q&A         : {core_pol_kept} unique x 2 = {core_pol_kept * 2}\n"
        f"  - Extra politics Q&A        : {extra_pol_kept} unique x 1 = {extra_pol_kept}\n"
        f"  - Cuisine spelling fixes    : {cuisine_kept} unique x 2 = {cuisine_kept * 2}\n"
        f"  - Conversational/general    : {conv_kept} unique x 1 = {conv_kept}\n"
        f"  - Curated seed convos       : {seed_kept} unique x 1 = {seed_kept}\n"
        f"  - Unique prompts total      : {fb_kept + core_pol_kept + extra_pol_kept + cuisine_kept + conv_kept + seed_kept}\n"
        f"  - Eval leakage              : {leak_hits}"
    )
    print("\nBreakdown by pillar:")
    for p, cnt in sorted(pillar_counts.items()):
        print(f"  {p:<28} {cnt:>4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
