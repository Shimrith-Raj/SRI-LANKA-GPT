# SRI-LANKA-GPT — Clean Project Context (Source of Truth)

**Last Updated:** 2027-01-01  
**Active Directory:** `C:\Users\Studio RedPix\Desktop\Sri Lankan History Model V2`  
**Live Local Studio UI:** `http://127.0.0.1:7861` (auto-detects `V4` vs `V5` adapter labels via `eval_summary_v{4,5}.json`)  
**Current work:** V6, aiming for 90% "fully correct" on both models. Phase 0 is done; Phase 1 (knowledge data) is in progress.  
**Latest trained:** V5 (Colab). The V5 adapters are not yet in `models/`, which still holds V4.  
**GitHub:** https://github.com/Shimrith-Raj/SRI-LANKA-GPT (`main`). Commit and push after every step.  
**Git History:** Preserved from V1 (`.git` intact inside V2)

---

## V6 goal and plan (started 2027-01-01)

**Goal:** 90% for both `Qwen3-1.7B` and `Qwen3-4B-Instruct-2507`, on the old 200-question eval **and** a fresh 200-question eval v3 that is never tuned against. Grading is fair (shared keyword grader plus an AI judge). Dev-80 picks checkpoints only.
**Decisions:** memory first. Lookup (RAG) is only a backup for the 1.7B if it falls short after V6. **The 90% metric is "fully correct"**: the judge's CORRECT verdict, meaning no wrong claim in the answer, not just the main fact right (decided 2027-01-01). So Phase 1 adds short-answer training and Phase 2 penalises added claims.

| Phase | What | Status |
| :--- | :--- | :--- |
| 0 | Fair measurement: shared grader, AI judge, eval v3, leak cleanup, honest V5 baseline | Done (V5 not yet scored on v3: needs the V5 adapters) |
| 1 | Knowledge data: fact bank, CPT with each fact rewritten 8–10 ways, confuser passages, about 350 false-premise items, **short answers with no padding** | In progress |
| 2 | Trainer V6: full fine-tuning CPT, short SFT, RPO with confuser negatives, optional GRPO | Built (`scripts/train_colab_v6.py`); not yet run on a GPU |
| 2b | Live training dashboard: watch each question and answer; live judge on your subscriptions (Claude via `claude -p`, Antigravity via `agy -p`) | Built (`dashboard/`) |
| 3 | Train on Colab, judge on all 3 sets, decide | Not started |
| 4 | Lookup backup for the 1.7B (BM25 + bge-small, RAFT training), only if needed | Not started |

Research basis (sources in the session research notes): Physics of LMs 3.1 (fact paraphrasing raised held-out QA from 9.7% to 96.6%), EntiGraph synthetic CPT, "LoRA Learns Less" (full fine-tuning beats LoRA for CPT), Gekhman 2024 (new facts in SFT raise hallucination), RAFT.

### Honest V5 baseline (Phase 0)

| Model | Old strict (hand overrides) | New keyword grader | **Judged: fully correct** | Judged: core fact right |
| :--- | :---: | :---: | :---: | :---: |
| V5 4B | 164/200 (82.0%) | 178/200 (89.0%) | **124/200 (62.0%)** | 179/200 (89.5%) |
| V5 1.7B | 112/200 (56.0%) | 117/200 (58.5%) | **46/200 (23.0%)** | 106/200 (53.0%) |

- **Fully correct** = the judge says CORRECT: the gold fact is stated and the answer contains no wrong claim that matters. **Core fact right** also counts PARTIAL: the main fact is right, but the answer adds a wrong extra claim or leaves something out.
- **Biggest finding:** the 4B usually knows the answer (89.5%), but 28% of its answers add an unasked false detail (wrong dates, invented battles, wrong districts). The 1.7B does the same, and also gets the core fact wrong far more often. Long answers padded with extras are now the main accuracy leak, on top of recall errors.
- The judge (Sonnet) was hand-checked on 29 items by Opus: 29/29 agree on pass vs fail (`data/eval/judge/CALIBRATION.md`).
- Dev-80 answers were never saved in the V5 reports, so dev-80 can't be rescored. V6 must save them.
- Full write-up: `ACCURACY_REPORT_V5_JUDGED.md` (by set, category, pillar and answer length: 4B answers of 30 words or fewer are 68% fully correct, longer ones 40%).
- Reports: `data/eval/reports/rescore_v5_grading_v6.json`, `judged_qwen3-{4b,1.7b}_v5.json`. Verdicts: `data/eval/judge/`.

### Phase 0 tools

- `scripts/grading.py`: shared keyword grader (normalises hyphens, number words, BCE/CE, year to century). The per-ID hand overrides are gone. Used by `scripts/evaluate_model.py`. V6's trainer will import it.
- `scripts/rescore_saved.py`: rescores saved answers with the current grader.
- `scripts/judge_eval.py`: `export` (keyword misses plus sampled or all passes) → judge → `merge` (reports strict, judged, lenient).
- `scripts/dedupe_eval_leaks.py`: removes training rows that near-duplicate eval/dev questions. It removed 23 rows. Rerun it after any rebuild. `build_master_sft.is_leaked` now has a difflib ≥ 0.8 check too.
- Eval v1/v2: 5 aliases added; 5 rubrics fixed (`geography_001`, Jaffna `ancient_005`, `people_005`, `cuisine_005` kiribath, `core_078`).
- `scripts/build_eval_v3.py` → `data/eval/sri_lanka_eval_v3.jsonl`: **200 fresh questions** (17 core + 3 false-premise per pillar). Every item has a `source_ref`. 0 leak hits against all training prompts and CPT question lines; all 200 reference answers pass the grader. **Never train on it; score it once per version.** Caveats: `forbidden_concepts` are wrong-claim phrases, not bare names, because the grader counts a forbidden term even when it is negated. Negation is off for the 3 'which is NOT' items. A few numbers follow the project's sources (Lotus Tower 350 m, Yala ~979 sq km). About 17 facts appear only in wiki CPT docs. Facts where the sources disagree were left out.

### Phase 1 progress

- `scripts/build_fact_bank.py` → `data/facts/fact_bank.jsonl`: **1,960 facts** (deterministic; 42 leak drops against 480 eval/dev questions). Fields: `id, pillar, entity, entity_type, question, answer, short_answer, source, confusers`. Built from the curated bank, V5 gold, V3 cards, SFT master and politics SFT, never from eval/dev. Known gaps: 1,453 empty `short_answer` (mostly wiki/open-ended), 585 facts with fewer than 2 confusers, heuristic entity tags. The teacher-model step will normalise these.
- **Teacher model (decided 2027-01-01):** open `Qwen/Qwen3-30B-A3B-Instruct-2507` (Apache 2.0) via vLLM on Colab. No API bill, and no terms questions about training on its outputs.
- `scripts/colab_datagen_v6.py` (resumable stages; outputs in Drive `SRI-LANKA-GPT-V6/out`):
  - **A normalize**: atomic facts and short answer, checked against the source.
  - **B rewrite**: 9 styles per fact, +3 for thin entities, including "not to be confused with" passages.
  - **C pairs**: about 2,000 EntiGraph-style entity-pair passages.
  - **D short_sft**: 2 questions per fact, answers of 40 words or fewer with at most 1 supporting detail.
  - **E false_premise**: about 400 items that correct a confuser-swapped premise.
  - **F verify**: drops any item with an unsupported claim. New numbers are rejected throughout.
  - There is a `--backend mock` for local plumbing tests.
- `notebooks/datagen_v6.ipynb` (built by `scripts/build_colab_v6_datagen_notebook.py`; self-contained): A100 80 GB preferred (~1–2 h; ~3–5 h on 40 GB with the FP8 repo, which may run out of memory). Output is `MyDrive/SRI-LANKA-GPT-V6/datagen_v6_out.zip`. Estimated ~4.5M generated tokens. **Not yet run on a real GPU.**
- `scripts/assemble_v6_data.py --in <unzipped out>` → `data/cpt/sri_lanka_v6_paraphrase_cpt.jsonl` (~22% Q&A mixed in), `data/sft/sri_lanka_v6_short_sft.jsonl`, `data/sft/sri_lanka_v6_fp_sft.jsonl`. Leak-filtered against eval v1/v2/v3 and dev.
- **Next:** run the datagen notebook → assemble → hand-check a sample (the same model writes and verifies) → Phase 2 trainer.

---

## Installed Models (`models/`) — Completed V4 (Ready for V5 Upgrade)

| Key | Folder | Base Model (Apache 2.0) | Adapter (`bfloat16`) | Status |
| :--- | :--- | :--- | :---: | :--- |
| **`qwen3-4b`** *(Default)* | `models/lora_qwen3-4b/` | `unsloth/Qwen3-4B-Instruct-2507` | `378.1 MB` (`r=96` rsLoRA) | Best installed V4 flagship (`127/200` = `63.5%` strict, `73.7%` concept, `20/20` retention, `0` CJK) |
| **`qwen3-1.7b`** | `models/lora_qwen3-1.7b/` | `unsloth/Qwen3-1.7B` | `266.1 MB` (`r=128` rsLoRA) | Fast V4 model (`109/200` = `54.5%` strict, `66.6%` concept, `0` CJK, `11/20` spot) |
| **`qwen2.5-1.5b`** | `models/lora_qwen2.5-1.5b/` | `unsloth/Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit` | `140.9 MB` (`r=64` rsLoRA) | V2 early baseline (`99/200` = `49.5%`) |

---

## Verified 200-Question 7-Way Benchmarks (Greedy `do_sample=False`, Zero RAG, Zero Leakage)

| Model | Combined 200 | Eval v1 (50) | Eval v2 (150) | Concept 200 | Retention (20) | FP (30) | CJK | Spot-20 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen2.5-1.5B-Instruct` | `54/200` (`27.0%`) | `17/50` (`34.0%`) | `37/150` (`24.7%`) | `46.8%` | `13/20` (`65%`) | `8/30` (`26.7%`) | `1` | `1/20` |
| V1 (Round 4) | `97/200` (`48.5%`) | `30/50` (`60.0%`) | `67/150` (`44.7%`) | `61.7%` | `14/20` (`70%`) | `11/30` (`36.7%`) | `5` | `5/20` |
| V2 (`Qwen2.5-1.5B-Instruct`) | `99/200` (`49.5%`) | `34/50` (`68.0%`) | `65/150` (`43.3%`) | `63.7%` | `17/20` (`85%`) | `10/30` (`33.3%`) | `2` | `2/20` |
| V3 (`Qwen3-1.7B`) | `97/200` (`48.5%`) | `33/50` (`66.0%`) | `64/150` (`42.7%`) | `63.0%` | `17/20` (`85%`) | `9/30` (`30.0%`) | **`0`** | `9/20` |
| V3 (`Qwen3-4B`) | `117/200` (`58.5%`) | `33/50` (`66.0%`) | `84/150` (`56.0%`) | `72.0%` | `19/20` (`95%`) | **`15/30` (`50.0%`)** | `1` | `12/20` |
| **V4 (`Qwen3-1.7B`)** | `109/200` (`54.5%`) | `37/50` (`74.0%`) | `72/150` (`48.0%`) | `66.6%` | `14/20` (`70%`) | `10/30` (`33.3%`) | **`0`** | `11/20` |
| **V4 (`Qwen3-4B-2507`)** | **`127/200` (`63.5%`)** | **`38/50` (`76.0%`)** | **`89/150` (`59.3%`)** | **`73.7%`** | **`20/20` (`100%`)** | `12/30` (`40.0%`) | **`0`** | **`14/20`** |

Full V4 details & question-by-question breakdown: `ACCURACY_REPORT.md` and `data/eval/reports/eval_summary_v4_both.json`.

---

## V5 Dual Pure-Weights Build (trained; results above. Old-grader score: 4B 164/200, 1.7B 112/200)

- **Notebook:** `notebooks/train_sri_lanka_v5_both.ipynb` (`0.74 MB`, self-contained, zero external API calls)
- **Trainer:** `scripts/train_colab_v5.py` (`--model {1.7b,4b}`, native 16-bit `bfloat16`, `MAX_SEQ_LENGTH = 1536`, fixed `use_rslora=True`)
  - **`1.7b` (`unsloth/Qwen3-1.7B`):** `r=64, lora_alpha=16` (`2.00×` rsLoRA scale, ~133 MB bf16), **`replay_ratio=0.16`** (protects 1.7B retention!), `cpt_lr=3.0e-5`, `sft_lr=6.5e-5`, `dpo_lr=4.0e-6`, `grpo_lr=2.0e-6`
  - **`4b` (`unsloth/Qwen3-4B-Instruct-2507`):** `r=96, lora_alpha=24` (`2.45×` rsLoRA scale, ~378 MB bf16), `replay_ratio=0.10`, `cpt_lr=3.0e-5`, `sft_lr=6.0e-5`, `dpo_lr=3.5e-6`, `grpo_lr=2.0e-6`
- **4 Forensic V4 Root Causes Fixed in V5 (See `V5_ACCURACY_RESEARCH.md`):**
  1. **Fixed rsLoRA scaling & Step-100 truncation:** V4 used `alpha=2*r` with `use_rslora=True`, creating `19.6×–22.6×` multipliers and prematurely stopping at `best_sft_step=100` (missing `39.2%` of Gold Q&As and `75.5%` of Wiki Q&As). V5 fixes scaling to `2.00×–2.45×`, runs all 3 epochs cleanly, and selects/soups checkpoints using a **zero-leakage 80-item closed-book dev probe (`sri_lanka_dev_qa.jsonl`)**.
  2. **Document-isolated CPT + 200 Atomic Entity Cards + 1.7B Anchors:** `packing=False` in Stage 1 CPT eliminates cross-entity causal bleed. Added 83 new V5 cards (incl. 6 dedicated `1.7B` anchor cards: `Ayubowan`/`Vanakkam`, `AKD`, `1818` vs `1848` rebellions, `2004` Indian Ocean tsunami, `Wayamba`/`Kurunegala`, and `Pandukabhaya` vs `Dutugamunu`) → **`1,021` Multi-Aug/EntiGraph/AdaptLLM passages**.
  3. **Pillar-balanced SFT + Wh- Presupposition Traps (`243` clean DPO pairs):** Added `236` concise front-loaded V5 Gold Q&As, lowered bulk Politics upsampling to `1x` (Curated Gold `2x`, Wiki `1x`), and expanded non-poisoning DPO with `120` `Why/Which/How` presupposition-trap pairs.
  4. **Confuser-Aware FactTune RPO + Stage 4 Verifiable Factuality GRPO + 3-Way Dev-QA Gate:** `K=2` on-policy mining (`380` Gold prompts) + `80`-prompt × `G=4` rollout GRPO (quadratic KL `0.04`, anti-tail-drift length penalty, `CONFUSER_MAP` lure penalty, CJK guard). Winning stage (`STAGE2_SFT` vs `STAGE3_RPO` vs `STAGE4_GRPO`) is chosen strictly by `Dev-QA-80`.
- **Expected Colab Outputs:** `eval_summary_v5_both.json`, `eval_full_v5_both.zip`, `lora_qwen3-1.7b_v5.zip`, `lora_qwen3-4b_v5.zip`.

---

## Clean Directory Map

- **`app.py`** — Multi-model FastAPI Studio UI (`POST /api/switch_model`, `enable_thinking=False`, auto-detects `V4`/`V5` labels, port `7861`)
- **`data/cpt/`** — `5,883` passages across 5 files (`9.20 MB`): includes `sri_lanka_v3_multiaug_cpt.jsonl` (`1,021` passages, `200` cards × `4` views + `21` EntiGraph + `200` AdaptLLM RC/Cloze)
- **`data/sft/`** — `sri_lanka_sft_master.jsonl` (`1,615` rows), `sri_lanka_sft_val.jsonl` (`150` rows), `sri_lanka_dev_qa.jsonl` (`80` items), `sri_lanka_dpo.jsonl` (`243` clean pairs)
- **`data/eval/`** — `sri_lanka_eval.jsonl` (`50`), `sri_lanka_eval_v2.jsonl` (`150`) (both got V6 alias and rubric fixes), `sri_lanka_eval_v3.jsonl` (`200`, fresh, never train on it), `judge/` (AI-judge batches, verdicts, calibration), `reports/`
- **`scripts/`** — V5 expansion & pipeline (`v5_knowledge_expansion.py`, `build_v3_cpt.py`, `build_master_sft.py`, `build_dpo_pairs.py`, `validate_dataset.py`, `evaluate_model.py`, `train_colab_v5.py`, `build_colab_v5_notebook.py`)
- **`notebooks/`** — `train_sri_lanka_v5_both.ipynb` (`0.74 MB`), `train_sri_lanka_v4_both.ipynb`, `train_sri_lanka_v3_both.ipynb`, `train_sri_lanka_l4.ipynb`
- **Docs:** `README.md`, `ACCURACY_REPORT_V5_JUDGED.md` (current honest baseline), `ACCURACY_REPORT.md`, `V3_ACCURACY_RESEARCH.md`, `V5_ACCURACY_RESEARCH.md`, `PROJECT_CONTEXT.md`


---

## V6 live training dashboard (`dashboard/`, added 2027-01-01)

- **Run:** `python dashboard/server.py`, then open http://127.0.0.1:7862. Paste the Colab `DASHBOARD URL` and `TOKEN`, which the training notebook prints, into the Source card. It can also tail a local events file or replay a saved run.
- **Shows:** a live loss chart with stage boundaries; a feed of each question with the model's answer, gold concepts, keyword badge, judge verdict and reason, and word count; a scoreboard of fully-correct % per set, category and pillar against the 90% target line; and a stage comparison.
- **Live judge:** headless CLIs on your own subscriptions, with no API keys, in batches of about 10.
  - **Claude**: `claude -p`, Sonnet (default live judge) / Haiku / Opus. Tools are disabled and it runs in an empty temp folder.
  - **Antigravity**: `agy -p --mode plan`. Models: Gemini Helium (efficient grader), Carbon, Neon, Hydrogen, and Claude 5.5 via Antigravity.
  - Provider, model and fallback can be switched at any time from dropdowns. It switches to the fallback automatically on a usage-limit error.
  - Verdicts are saved in the `judge_eval.py` format. Claude is a judge only, never a training-data writer.
- **Protocol:** `docs/V6_LIVE_EVENTS.md` (trainer → `events.jsonl` on Drive, served from Colab over a token-protected cloudflared quick tunnel).
- **Tested:** the API and UI with a fake run, the token check, replay, fallback (with a faked CLI), and one real 3-item batch per provider (Claude Haiku 11 s, Gemini Helium 18 s). Not yet tested against a real Colab tunnel. The usage-limit error matching is a best guess.


---

## V6 trainer (`scripts/train_colab_v6.py`, built 2027-01-01)

- **Stage 1 CPT, full fine-tuning** (default `--cpt-mode full`): lr 2e-5 (1.7B) / 1.5e-5 (4B), 2 epochs, cosine, 3% warmup, V5 replay and no packing. It runs in a child process and saves a 16-bit base. Unsloth's `get_peft_model` does nothing on a fully fine-tuned model, so later stages reload that base.
  - `--cpt-mode lora` fallback: r=256, with embed/lm_head in `modules_to_save` at 5e-6.
  - `--cpt-precision` sets the fp32 master weights where memory allows.
  - Memory: 1.7B on L4 (bf16, 2×8) or A100 (fp32 master weights); 4B on A100-40 (bf16, 2×8) or A100-80 (fp32 master weights, 4×4).
- **Stage 2 SFT:** LoRA r=64, alpha 16 (rsLoRA ×2.0), 2 epochs, dev-80 after each epoch, plus a top-2 checkpoint soup. Data: v6 short-answer SFT, v6 false-premise SFT, and master rows with answers of 50 words or fewer (863 kept, 740 longer ones dropped).
- **Stage 3 RPO:** V5's gentle RPO plus on-policy mining (answers of 50 words or fewer), plus 300 confuser-swap and 300 padding hard negatives from the fact bank, all leak-filtered.
- **Stage 4 GRPO** (`--grpo`, default on): penalty for answers over 40 words.
- **Selection** on dev-80. **Every answer is saved**: dev-80 per stage, v1+v2 per stage, and v3 on the final winner only. Outputs: `eval_full_qwen3-{m}_v6.json`, `eval_summary_v6_both.json`, and a merged 16-bit model zip on Drive (4B ≈ 8 GB).
- **Live events** per `docs/V6_LIVE_EVENTS.md`; the notebook starts the token server and cloudflared tunnel for the dashboard.
- **CLI:** `--model {1.7b,4b}`, `--cpt-mode`, `--grpo/--no-grpo`, `--smoke`, `--dry-run`. The dry run passes for both models.
- **Notebook:** `scripts/build_colab_v6_notebook.py` → `notebooks/train_sri_lanka_v6_both.ipynb`. It refuses to build until `assemble_v6_data.py` has produced the v6 data (`--allow-missing-v6` is for tests only).
- **Risks before the first run:** no GPU code has run yet, so run `--smoke` first. 4B full FT on A100-40 is untested. The cloudflared tunnel is untested. The padding check is heuristic.

- **Data check tab** (added 2027-01-01): `python dashboard/server.py` → http://127.0.0.1:7862/#datacheck. It loads a datagen output folder, draws a reproducible stratified sample (default 60), and has Gemini Helium (default) or Claude Sonnet/Haiku check each item against its source atomic facts: PASS/FAIL with one of seven failure types. It shows agreement with the teacher's own check, a full-data pass estimate with a Wilson 95% interval, and "Export failed ids" (`failed_ids.txt`). Runs are saved under `dashboard/runs/datacheck_<ts>/`.
  - Tested with 6 planted wrong items: Helium and Haiku failed all 6, with the right failure types, and one prompt injection was ignored.
  - This is the independent check on teacher data, since Qwen3-30B both writes and self-checks it.


## V6 judged benchmark (`scripts/benchmark_v6.py`, added 2027-01-01)
- Run after training: `python scripts/benchmark_v6.py --in <dir with eval_full_*_v6.json> --models 4b 1.7b --backend agy --judge-model gemini-helium-low --fallback claude:sonnet`. It judges the winner's answers on v1+v2 (200) and v3 (200), and `--judge-dev` adds dev-80.
- Outputs: `data/eval/reports/judged_qwen3-{m}_v6.json` and `ACCURACY_REPORT_V6_JUDGED.md`, in the V5 report's layout with V5→V6 deltas and a PASS/FAIL line against 90% on both the old 200 and v3. The verdict cache in `data/eval/judge/v6/` is keyed by answer hash, so runs resume. Exit code 2 means some answers are still unjudged.
- Tested: with the cached V5 verdicts it reproduces V5 exactly (4B 124/200, 1.7B 46/200, length split 107/158). One real 3-item batch per backend parsed correctly (Helium 17 s, Haiku 12.5 s).
- **Judge choice:** use Gemini Helium or Sonnet, not Haiku. Haiku passed a wrong "Danture victory over the Cholas" answer that Helium marked PARTIAL. V5 was judged by Claude subagents, so a different judge may move scores by a few points. Rejudging V5's 400 saved answers with Helium would measure that.
- Not yet tested on real V6 trainer output or real v3 answers.


## V6 data, first run and the V6.1 fix (2027-01-01)
- **First Colab datagen run:** A100 40 GB, about 39 minutes, about 7 compute units. The teacher's self-check passed rewrite 73%, pairs 89%, short_sft 92% and false_premise 89%. Assembled, that gave CPT 19,890 rows (~2.78M tokens), short SFT 3,511 and FP SFT 378, covering 1,933 of 1,960 facts. These files were not committed.
- **Independent check:** Gemini Helium on a 60-item sample (`dashboard/runs/datacheck_20270101_230004`) passed pairs 15/15, short_sft 11/15, false_premise 5/15 and rewrite 3/15. The teacher had passed 15 items that Helium failed.
  - Rewrites padded thin facts with plausible filler that isn't in the facts: "a period marked by political and economic challenges", chili powder "often includes cumin, garlic powder and oregano". That is the extra-claims habit that cost V5 the most points.
  - Some false-premise questions were really true questions answered "the premise is wrong" (20th Amendment).
- **V6.1 fix (`colab_datagen_v6.py`):**
  - Rewrite length now scales with the number of facts (about 20 words per fact + 20, capped at 150), filler phrases are banned, and temperature is 0.5.
  - False-premise questions must contain the wrong name word for word; there is a string check, `no_wrong_name`.
  - Verification goes sentence by sentence against numbered facts and fails a true premise called false.
  - `--redo rewrite false_premise` sets the old outputs and their verdicts aside as `*.old.jsonl`.
  - The notebook's `REDO_V61 = True` reruns only those two steps plus verification.
  - The data-check rubric for false premises now accepts corrections where the facts state the right answer but never mention the wrong name.

- **Accuracy report V2→V6** (PDF, 8 pages): `reports/ACCURACY_REPORT_V2_TO_V6.pdf`, rebuilt with `python scripts/build_accuracy_pdf.py`. It falls back to headless Edge because WeasyPrint lacks Pango/GTK on this PC.
  - Keyword strict on 200 questions: V2 1.5B 49.5%; V3 1.7B 48.5% / 4B 58.5%; V4 54.5% / 63.5%; V5 56.0% / 82.0%.
  - V5 AI-judged fully correct: 23.0% / 62.0%.
  - V6 is not trained yet, so its results table is a placeholder for `benchmark_v6.py`.
- **V6.1 Colab rerun started 2027-01-01 17:52 UTC** on an A100.

- **V6.1 rerun done** (18:20 UTC, about 28 minutes including setup, about 4–5 units; runtime disconnected).
  - Teacher self-check: rewrite 87% (1,579 of its 2,422 fails are passages under the 30-word floor, i.e. thin facts that were no longer padded), false_premise 84% (9 dropped by the new `no_wrong_name` check).
  - Assembled V6 data: CPT 23,400 rows (~2.38M tokens, down from 2.78M once the padding went), short SFT 3,513, FP SFT 371, covering 1,935 of 1,960 facts.
- **Helium recheck of V6.1** (60 items, seed 61, `dashboard/runs/datacheck_20270101_235505`):
  - rewrite 15/15 (was 3/15), short_sft 14/15, pairs 11/15 (pairs were not regenerated; 2 of the 4 fails were already dropped by the teacher), false_premise 10/15. Overall 83.3% (was 56.7%).
  - Of the items the teacher kept (which are what trains), Helium failed 7 of 48 (15%, was 35%).
  - Remaining weak spot: false premises. Some are still real questions treated as false premises (Southern Province, Batticaloa vs Ampara). The FP set is small (371), so Helium could screen all of it.
- **False-premise screen (2027-01-02):** Gemini Helium checked all 376 teacher-kept FP items (`dashboard/runs/datacheck_20270102_000738`, no Colab units): 257 pass, 119 fail. Failure types: 70 premise_not_corrected (real questions called false), 36 unsupported_claim, 7 wrong_entity_swap, others 6.
  - A hand check of 8 random failures agreed with Helium every time. For example, "What is Ambalantota?" was answered "not a recognized place", and Wilpattu was called "not the correct name for Yala". Training on these would teach the model to deny real places.
  - The 119 ids are in `data/eval/judge/v6/fp_helium_failed_ids.txt` and are dropped with `assemble_v6_data.py --drop-ids`. FP SFT is now **253 rows**, with none of the dropped ids in the CPT Q&A mix.
  - The root cause is that confusers are real entities, so a swapped question is often a valid question. If more FP data is needed, generate premises from wrong attributes (a wrong date, place or builder) rather than a swapped entity name.

## V6 smoke test on Colab (2027-01-02) — PASSED
- Ran on an A100 80 GB High-RAM, run id `v6_20270101_190928`. Both models went through every stage with no errors: full-FT CPT with fp32 master weights (1.7B bs 8×2, 4B bs 4×4), LoRA SFT, RPO (127 pairs, including 40 confuser-swap and 40 padding negatives), GRPO, dev-80 gating, v1+v2 and v3 eval on the winner, and the 16-bit merge.
  - Times: 1.7B 5.4 min, 4B 6.9 min.
  - Live events: 1,040 eval_item, 61 train_log and 28 stage_result events were written to Drive.
  - Scores are meaningless at smoke size (40 rows, a few steps).
- Cost: about 12 compute units, including about 45 minutes idle waiting for the Drive prompt. The first Drive mount timed out because it wasn't approved, and the rerun from cell 4 worked.
- **Fixes after the smoke test:**
  - The zip cell now picks up `*_smoke` files (it had zipped 0 files).
  - Smoke runs no longer zip merged models to Drive. This one wrote 3.2 GB + 7.5 GB of throwaway `merged_qwen3-*_v6_smoke.zip` to `MyDrive/SRI-LANKA-GPT-V6`; they are safe to delete by hand, since the Drive connector can't delete them.
- `benchmark_v6.py` was checked against the real V6 output format: it reads 120 winner answers per smoke model (80 v1+v2, 40 v3), and Helium judged 6 of them end to end in 25 s.

## V6 full training run (started 2027-01-02, run id `v6_20270101_203602`)
- Colab, standard A100 40 GB (High-RAM off, about 9.6 units/h). Both models train in one notebook run. On 40 GB the 4B's CPT runs in pure bf16 (bs 2 × ga 8, `fp32_master=False`).
- **Qwen3-1.7B finished** (~79 min). CPT took ~54 min. The dev-80 winner is **RPO**. Live Sonnet judge, fully correct:

  | Set | Fully correct | Keyword |
  |---|---|---|
  | **eval v3 (fresh 200)** | **75/200 = 37.5%** (35 partial, 90 wrong) | 53.5% |
  | v1+v2 (old 200) | 146/200 = 73.0% (v1 39/50, v2 107/150) | 75.5% |
  | dev-80 | 50/80 = 62.5% | 70% |

  - Per stage on dev-80: sft_epoch1 44, sft_epoch2 42, sft_soup 45, sft 47, rpo 50, grpo 50.
  - The gap between v3 and the old 200 is contamination from tuning against the old 200; v3 is the honest score.
  - A hand check of 6 v3 WRONG answers agreed with the judge every time. The model still confuses taught facts (Fort Frederick → "Dutch Reformed Church", 9th → 10th president, '43 Group → "Impresario Club").
  - The 1.7B is far from 90% closed-book, so per the plan it needs Phase 4 (lookup) for 90%.
- **Qwen3-4B finished** (143.5 min; CPT ~95 min in pure bf16). The dev-80 winner is **SFT**. Live Sonnet judge, fully correct:

  | Set | Fully correct | Keyword |
  |---|---|---|
  | **eval v3 (fresh 200)** | **100/200 = 50.0%** (24 partial, 76 wrong) | 61.5% |
  | v1+v2 (old 200) | 163/200 = 81.5% (v1 43/50, v2 120/150; V5 judged 62%) | 82.0% |
  | dev-80 | 57/80 = 71.3% | 78.8% |

  - Per stage on dev-80: sft_epoch1 51, sft_epoch2 54, sft_soup 53, sft 57, rpo 53, grpo 55.
  - On v3, core factual is 54.7% but false premise only 23.3%.
- **Run cost:** about 36.6 Colab units (141.4 → 104.8). The runtime was disconnected and deleted after the zip cell.
- **On Drive** (`MyDrive/SRI-LANKA-GPT-V6`): `eval_full_v6_both.zip` (0.5 MB), `merged_qwen3-1.7b_v6.zip` (3.22 GB) and `merged_qwen3-4b_v6.zip` (7.50 GB).
- **Verdict:** neither model reaches 90% closed-book on fresh questions (4B 50%, 1.7B 37.5%).
- Confirm all scores with `scripts/benchmark_v6.py` once the eval JSONs are on Drive.

## Dashboard redesign and per-model fix (2027-01-02)
- **Bug:** one run holds both models, but the server keyed items, verdicts and stage results by `stage|id`, so 4B answers would have overwritten the 1.7B's and reused its verdicts.
  - `dashboard/server.py` now keys everything by model (`model|stage|id`, including the judge queue and answer-hash cache).
  - Old verdict lines without `model_key` belong to the run's first model. New verdicts carry `model_key`.
  - The loss step restarts at 0 for each model.
  - `/api/state`, `/api/items`, `/api/train` and `/api/scoreboard` take `?model=` (default: the model training now) and return `models`, `active_model` and `model_summary`.
  - On startup the server reconnects the saved remote or file source.
- **Redesign** (Opus agent, redesign skill):
  - Top bar with tabs and a Settings drawer; the old sidebar is gone.
  - Run summary with a 1.7B/4B switcher, stage, a step progress bar, judge and queue.
  - Fully correct per set against the 90% target, and a 1.7B vs 4B table at the winner stage.
  - Feed rows: question, then answer, then a small verdict label; gold and reference on expand.
  - Dark grey palette with one accent. Green, amber and red are used only for verdicts. No gradients or emoji.
- Verified on the live run: the 1.7B numbers are identical before and after, nothing was re-judged, and there are no console errors.

## Accuracy report V2→V6, final (2027-01-02)
- `reports/ACCURACY_REPORT_V2_TO_V6.pdf` (11 pages, built by `scripts/build_accuracy_pdf.py` from the V6 events and verdicts, with headless Edge) is written for outside readers. It has:
  - a title page and a one-page summary
  - plain-word definitions
  - the V2–V6 progress, the V6 results and the dev-80 stages
  - the v3 breakdown, six real misses, limits and next steps
  - a method appendix
- Extra findings in the report:
  - The 4B keyword score on the fixed grader fell from V5's 89.0% to 82.0%, while the judged score rose from 62.0% to 81.5%.
  - On the 170 factual v3 questions, the 4B began "The premise is wrong" 13 times and the 1.7B 14 times. The false-premise training is a likely cause.
  - The 1.7B's v3 score is 41.2% on factual questions and 16.7% on false-premise questions.
- `app.py` now loads V6 merged model folders (`models/merged_qwen3-{4b,1.7b}_v6`, no `adapter_config.json`) in 4-bit NF4 and prefers the V6 4B.
- **Local test (2027-01-02):**
  - Both merged V6 models are in `models/merged_qwen3-{1.7b,4b}_v6`, git-ignored. They were downloaded from Drive; the zips are in `~/Downloads`.
  - `python app.py` opens http://127.0.0.1:7861 with the V6 4B by default. It runs in 4-bit on the RTX 3050, using about 2.5 GB of VRAM at about 6–7 tokens/s.
  - Base mode and side-by-side compare are not available for merged V6 models. The page shows an error instead.
