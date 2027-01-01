# SRI-LANKA-GPT — V4 Accuracy Report (7-Way, 200 Questions)

All runs: greedy decoding, zero RAG, no tools, same system prompt, 0% train/eval leakage (no exact matches, no Jaccard ≥ 0.65).

## Scoreboard

| Model | Combined 200 | Eval v1 (50) | Eval v2 (150) | Concept | Retention (20) | False-premise (30) | CJK drift | Spot-20 | Adapter |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base Qwen2.5-1.5B | 54 (27.0%) | 17 | 37 | 46.8% | 13 | 8 | 1 | 1 | — |
| V1 | 97 (48.5%) | 30 | 67 | 61.7% | 14 | 11 | 5 | 5 | 1007 MB |
| V2 (Qwen2.5-1.5B) | 99 (49.5%) | 34 | 65 | 63.7% | 17 | 10 | 2 | 2 | 140.9 MB |
| V3 (Qwen3-1.7B) | 97 (48.5%) | 33 | 64 | 63.0% | 17 | 9 | 0 | 9 | 133.1 MB |
| V3 (Qwen3-4B) | 117 (58.5%) | 33 | 84 | 72.0% | 19 | **15** | 1 | 12 | 252.1 MB |
| **V4 (Qwen3-1.7B)** | 109 (54.5%) | 37 | 72 | 66.6% | 14 | 10 | **0** | 11 | 266 MB |
| **V4 (Qwen3-4B-2507)** | **127 (63.5%)** | **38 (76%)** | **89 (59.3%)** | **73.7%** | **20 (100%)** | 12 | **0** | **14** | 378 MB |

> [!NOTE]
> Spot-20 is the exact-entity check: the answer must name the right entity. It was recomputed for all 7 models with the same rule (all required names present). Under that rule, V3-4B scores 12 and V2 scores 2; earlier reports said 11 and 1.

## The two final training steps: SFT vs RPO

Each model gets a question-answer training step (SFT) and then a preference step (RPO). A safety gate keeps the RPO result only if it scores better than SFT.

| Model | After SFT | After RPO | Result |
| :--- | :---: | :---: | :--- |
| V4-4B | 125 (62.5%) | 127 (63.5%) | RPO kept (+2) |
| V4-1.7B | 102 (51.0%) | 109 (54.5%) | RPO kept (+7) |

## V4-4B by topic (strict pass %)

| Topic | % | Topic | % |
| :--- | :---: | :--- | :---: |
| Colonial & modern history | 75 | Ancient & medieval history | 65 |
| Economy & governance | 75 | Geography & climate | 65 |
| People & languages | 70 | Culture & festivals | 60 |
| Religions | 60 | UNESCO landmarks | 60 |
| Wildlife | 60 | **Cuisine** | **45** |

## Question-by-question changes

- **V4-4B vs V3-4B:** 93 kept, +34 gained, −24 lost (net **+10**).
- **V4-1.7B vs V3-1.7B:** +41 gained, −29 lost (net **+12**).
- **V4-4B vs V2:** net **+28**.
- V4-4B answers 19 questions that Base, V1 and V2 never got right, and 4 questions that none of the 5 earlier models got right.

## Honest verdict

- **Best model so far:** V4-4B. It is up 5 pts on V3-4B and 14 pts on V2. It keeps 100% of general knowledge (retention) and never drifts into Chinese.
- **Is it 90%?** No. It scores 63.5% strict and 73.7% on concepts.
- **Is it safe for schools without a teacher checking?** No. Some answers are confidently wrong, for example:
  - Masks: says *Ambalantota* instead of Ambalangoda.
  - Nine Arch Bridge: places it in *Anuradhapura* instead of Ella.
  - *Gamperaliya*: credits Shehan Karunatilaka instead of Martin Wickramasinghe.
  - Coconut-milk rice: says *kottu* instead of kiribath.
  - Wilpattu: calls it "southeast".
  - UNESCO sites: says "16".
  - Koneswaram: says it is Nallur.
- **Some failures are the grader's fault:** a few correct answers fail only because they skip extra keywords. Examples: "Cinnamomum verum" without "coumarin", and "goraka" without "black pepper". So the true accuracy is somewhat higher than 63.5%.
- **False-premise questions dropped:** the score for questions with a false assumption built in went from 15 to 12. The new data alone did not make the model push back on wrong assumptions.

## Next steps (pure weights, no RAG)

1. **Targeted Gold Q&A:** add many rephrased Q&As for every failed fact, in cuisine, culture and UNESCO first.
2. **Grader audit:** add answer aliases and drop non-essential keywords so scores reflect real correctness.
3. **More false-premise training:** add pairs that train the model to correct a wrong assumption, to recover the lost pushback.
4. **Bigger model:** Qwen3-8B is likely +8–12 pts, but it will not fit in 4 GB VRAM without heavy CPU offload, so it would run slowly.
