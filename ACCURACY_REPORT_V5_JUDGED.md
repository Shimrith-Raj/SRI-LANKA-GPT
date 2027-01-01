# SRI-LANKA-GPT — V5 Accuracy Report (Judged, V6 Phase 0 Baseline)

**Date:** 2027-01-01
**Models:** V5 `Qwen3-4B-Instruct-2507` + LoRA (winning stage RPO) and V5 `Qwen3-1.7B` + LoRA (winning stage GRPO), trained on Colab
**Test:** 200 closed-book questions: eval v1 (50) + eval v2 (150). Greedy decoding, no retrieval.
**V6 target:** 90% **fully correct** on this set and on the fresh eval v3.

---

## 1. Headline

| Model | Old score (V5 grader + hand overrides) | New keyword grader | **Fully correct (judged)** | Main fact right (judged) | Wrong |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **V5 4B** | 164/200 (82.0%) | 178/200 (89.0%) | **124/200 (62.0%)** | 179/200 (89.5%) | 21 |
| **V5 1.7B** | 112/200 (56.0%) | 117/200 (58.5%) | **46/200 (23.0%)** | 106/200 (53.0%) | 94 |

- **Fully correct**: the judge's verdict is CORRECT. The answer states the gold fact and makes no other false claim that matters. **This is the V6 metric.**
- **Main fact right**: CORRECT or PARTIAL. The main fact is right, but the answer adds a false detail or leaves something out.
- 95% margin on 200 questions: about ±7 points at 62% and ±6 points at 23%.
- Gap to 90% fully correct: **4B needs +56 questions, 1.7B needs +134.**

## 2. By test set and category

| Slice | 4B fully correct | 4B main fact right | 1.7B fully correct | 1.7B main fact right |
| :--- | :---: | :---: | :---: | :---: |
| Eval v1 (50) | 41/50 (82.0%) | 48 (96.0%) | 11/50 (22.0%) | 31 (62.0%) |
| Eval v2 (150) | 83/150 (55.3%) | 131 (87.3%) | 35/150 (23.3%) | 75 (50.0%) |
| v2 core factual (100) | 52/100 (52.0%) | 87 (87.0%) | 19/100 (19.0%) | 46 (46.0%) |
| v2 false premise (30) | 16/30 (53.3%) | 25 (83.3%) | 5/30 (16.7%) | 12 (40.0%) |
| v2 robustness / retention (20) | 15/20 (75.0%) | 19 (95.0%) | 11/20 (55.0%) | 17 (85.0%) |

Eval v1 scores much higher for the 4B (82% vs 55%). v1 is older, and earlier versions were tuned against it more often.

## 3. By topic pillar (20 questions each)

| Pillar | 4B fully correct | 4B main fact right | 1.7B fully correct | 1.7B main fact right |
| :--- | :---: | :---: | :---: | :---: |
| UNESCO landmarks | **16 (80%)** | 19 | 7 (35%) | 12 |
| Cuisine & food | 15 (75%) | 16 | 5 (25%) | 9 |
| Geography & climate | 14 (70%) | 19 | 5 (25%) | 14 |
| People, languages, society | 14 (70%) | 19 | 3 (15%) | 9 |
| Colonial & modern history | 13 (65%) | 19 | 5 (25%) | 9 |
| Economy, governance, symbols | 13 (65%) | 19 | 4 (20%) | 11 |
| Wildlife & biodiversity | 12 (60%) | 17 | 4 (20%) | 10 |
| Culture, arts, festivals | 11 (55%) | 19 | 3 (15%) | 9 |
| Religions & philosophy | 9 (45%) | 16 | 5 (25%) | 13 |
| **Ancient & medieval history** | **7 (35%)** | 16 | 5 (25%) | 10 |

Weakest areas: for the 4B, ancient history and religion (dates, kings and chronicles); for the 1.7B, every pillar.

## 4. Why answers fail

**4B: it usually knows the answer, but it pads.** The main fact is right 89.5% of the time, yet 55 of those 179 answers add an unasked false detail. Examples: a wrong reign year, an invented battle ("Danture"), "Galle" called a capital, the wrong Act number, the wrong film year, a Bodhi tree placed at Mihintale. Only 21 answers are wrong at the core: look-alike swaps such as Thuparamaya for Lovamahapaya, Nallur for Kataragama, and Lankatilaka for Koneswaram, plus 5 accepted false premises.

**Length makes it worse.** Answers of 30 words or fewer are fully correct **68%** of the time (107/158). Longer answers manage **40%** (17/42). The median CORRECT answer is 23 words; the median PARTIAL answer is 29.

**1.7B: recall and padding.** 94 answers are wrong at the core, and 60 more are padded with false details. A spot check found the needed fact in the training data for 20/20 failures. So this is recall and binding error (Malwatu Oya for Mahaweli, Sanghamitta for Mahanama, "Petronas Tower" for Lotus Tower), not missing data. It accepts 18 of 30 false premises.

| Length | 4B fully correct | 1.7B fully correct |
| :--- | :---: | :---: |
| 30 words or fewer | 107/158 (68%) | 36/136 (26%) |
| More than 30 words | 17/42 (40%) | 10/64 (16%) |

## 5. How this was measured

1. **Keyword grader** (`scripts/grading.py`): the V5 grader plus normalisation for hyphens, number words, BCE/CE and year-to-century. The hand overrides for 6 IDs were removed, 5 missing aliases were added, and 5 rubrics were fixed. The new keyword score is 89.0% (4B) and 58.5% (1.7B). It still credits answers that contain false extra claims.
2. **AI judge** (`scripts/judge_eval.py`): a Claude Sonnet judge graded **all 200 answers** for each model against the gold concepts and reference answer, using its own knowledge to catch errors. Verdicts are CORRECT, PARTIAL or WRONG (`data/eval/judge/`).
3. **Calibration:** Claude Opus hand-checked 29 random verdicts and agreed with the judge on **29/29** pass-vs-fail calls. The 3 small disagreements were all PARTIAL vs WRONG, which doesn't change the score (`data/eval/judge/CALIBRATION.md`).
4. **Leak cleanup:** 23 training rows that near-duplicated eval or dev questions were removed (`scripts/dedupe_eval_leaks.py`). V5 was trained before this cleanup, so its scores may still be slightly inflated.

**Limits:**
- This 200-question set has been tuned against over many versions, so treat it as optimistic.
- The fresh **eval v3** (200 questions) is built but V5 hasn't been scored on it: the V5 adapters aren't on this machine.
- The **dev-80** set can't be rescored, because V5 didn't save those answers.
- Judge verdicts are one model's reading. Borderline PARTIAL/WRONG calls are listed in the judge notes.

## 6. What V6 changes because of this

| Finding | V6 response |
| :--- | :--- |
| False extra claims cost the 4B 27.5 points | Short-answer SFT: 40 words or fewer, with at most one supporting detail, all drawn from the fact bank. RPO penalises added claims. |
| Look-alike swaps (both models) | "Not to be confused with" CPT passages and confuser-swap hard negatives |
| 1.7B recall errors on facts it was trained on | Each fact rewritten 8–10 ways in CPT, and full fine-tuning for the CPT stage |
| False premises (4B 53%, 1.7B 17%) | About 400 premise-correcting examples, with true-premise replay |
| Inflated old scores | Judged "fully correct" metric; fresh eval v3 scored once per version |

Data files: `data/eval/reports/judged_qwen3-{4b,1.7b}_v5.json`, `data/eval/reports/rescore_v5_grading_v6.json`, `data/eval/judge/*_verdicts.jsonl`.
