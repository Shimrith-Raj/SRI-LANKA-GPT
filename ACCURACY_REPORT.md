# SRI-LANKA-GPT — V5 Accuracy Report (200 Questions)

All runs: greedy decoding, zero RAG, no tools, same system prompt. No eval *prompt* appears in any training file (0 exact matches, 0 Jaccard ≥ 0.65). The previous V4 report is kept in `ACCURACY_REPORT_V4.md`.

> [!IMPORTANT]
> **Read the honesty note before quoting the 82%.** V5 training data was written after studying V4's failed eval questions, so it teaches many of the *facts* the eval asks about (never the questions themselves). The 200-question score therefore overstates how well the model handles questions it has never seen. The separate 80-question dev probe (never trained on, never used to write data) is the better guide: **66% for 4B, 44% for 1.7B**.

## Scoreboard

| Model | Combined 200 | Eval v1 (50) | Eval v2 (150) | Concept | Retention (20) | False-premise (30) | CJK | Spot-20 | Adapter |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base Qwen2.5-1.5B | 54 (27.0%) | 17 | 37 | 46.8% | 13 | 8 | 1 | 1 | — |
| V2 (Qwen2.5-1.5B) | 99 (49.5%) | 34 | 65 | 63.7% | 17 | 10 | 2 | 2 | 140.9 MB |
| V3 (Qwen3-4B) | 117 (58.5%) | 33 | 84 | 72.0% | 19 | 15 | 1 | 12 | 252.1 MB |
| V4 (Qwen3-1.7B) | 109 (54.5%) | 37 | 72 | 66.6% | 14 | 10 | 0 | 11 | 266 MB |
| V4 (Qwen3-4B-2507) | 127 (63.5%) | 38 | 89 | 73.7% | 20 | 12 | 0 | 14 | 378 MB |
| **V5 (Qwen3-1.7B)** | **112 (56.0%)** | 35 | 77 | 67.8% | 18 | 14 | 1 | 12 | 133 MB |
| **V5 (Qwen3-4B-2507)** | **164 (82.0%)** | 42 | 122 | 86.6% | 20 | 18 | 0 | 16 | 378 MB |

"Calibrated" score (drops a few unasked bonus keywords from 6 eval items; the strict score above is unchanged): V5-4B **83.5%**, V5-1.7B **56.5%**.

## V5-4B: +37 questions over V4 (+18.5 pts)

- 48 questions gained, 11 lost versus V4-4B.
- Core factual: 57 → **84 / 100**. False-premise: 12 → **18 / 30**. Retention: still 20/20. Zero Chinese-character drift.
- Winner chosen by the dev probe: **STAGE3_RPO** (164). The SFT stage scored 162 and the GRPO stage 166, but GRPO produced one Chinese-character answer on the dev probe, so the safety gate rejected it.
- Best SFT checkpoint was a 0.60/0.40 blend of epochs 3 and 2 (dev 48/80 for epoch 3 alone).

Strict pass by topic (V5-4B, of 20 each):

| Topic | Pass | Topic | Pass |
| :--- | :---: | :--- | :---: |
| Colonial & modern history | 19 | People & languages | 16 |
| Economy & governance | 19 | UNESCO landmarks | 16 |
| Culture & festivals | 18 | Cuisine | 15 |
| Geography & climate | 18 | Wildlife | 15 |
| Ancient & medieval | 14 | Religions | 14 |

Cuisine, V4's weakest topic (45%), is now 75%.

## V5-1.7B: modest gain, retention fixed

- 112 vs 109 (+3). 36 gained, 33 lost — mostly a reshuffle, so treat this as roughly "same accuracy, healthier".
- Retention recovered from 14/20 → **18/20** (the higher general-knowledge replay worked). False-premise 10 → 14.
- Core factual is the weak spot (45/100). The 1.7B model does not have enough capacity to hold all these facts, as expected.
- One answer on the 200 set contains Chinese characters (the gate saw none on the 80-question dev probe).

## Generalisation check (dev probe, never trained on)

| Stage | V5-4B | V5-1.7B |
| :--- | :---: | :---: |
| After SFT | 50/80 | 34/80 |
| After RPO | 53/80 | 35/80 |
| After GRPO | 54/80 | 35/80 |

So 4B gets about two-thirds of fresh questions right. That gap to 82% is the contamination effect described above, and is the number to expect for real use.

## Remaining mistakes in V5-4B (36 of 200)

Real factual errors:
- Lovamahapaya question: names Thuparamaya.
- Pigeon Island named for Bundala's and Kumana's questions.
- Horton Plains cliff: calls it a Pidurutalagala drop instead of World's End.
- Bodhi sapling: credits Mahinda, not Sanghamitta.
- Trincomalee Swami Rock temple: calls it Lankatilaka instead of Koneswaram.
- Hill-country loop: "Mirissa Spiral" instead of Demodara Loop.
- Olympics 1948/2000: second medallist given as Arjuna Ranatunga.
- Muralitharan: 634 ODI wickets (should be 534).
- Several Sigiriya/Dutugamunu and Polonnaruwa-vs-Anuradhapura false-premise questions still get accepted or mangled.

Probably answered correctly but marked wrong by the keyword grader: cinnamon (*Cinnamomum verum*), "8 UNESCO sites", Palk Strait, Brownrigg/Kandyan Convention, Sinharaja (natural site). True accuracy is a little above 82%.

## Training notes

- 4B took 64 min on an L4 after the out-of-memory fix (CUDA graphs off, batch 2). 1.7B took 31 min.
- The GRPO stage barely trained on 4B: 72 of 80 prompts produced identical rewards and were skipped, so only 2 update steps ran. Its +2 is within noise.
- Only 18 on-policy mistakes were mined for 4B (one sample per prompt), so its RPO stage leaned on the static pairs.

## Verdict

- **Best model:** V5-4B, 82% on the 200 set and ~66% on fresh questions, up from 63.5% in V4. It is the first version that answers most Sri Lanka basics correctly and keeps 100% of general knowledge.
- **Still not safe for unsupervised school use.** About one in three fresh questions is wrong, and some mistakes are confident (wrong temple, wrong medallist).
- **Next steps:** (1) build a second, fully unseen 200-question test set so scores can be trusted; (2) add data for the remaining confusions above; (3) give GRPO harder prompts so rewards differ within a group; (4) consider Qwen3-8B with CPU offload if 4B plateaus.

Raw data: `data/eval/reports/eval_summary_v5_both.json`, `eval_full_qwen3-1.7b_v5.json`, `eval_full_qwen3-4b_v5.json`.
