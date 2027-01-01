# SRI-LANKA-GPT — Clean Project Context (Source of Truth)

**Last Updated:** 2027-01-01  
**Active Directory:** `C:\Users\Studio RedPix\Desktop\Sri Lankan History Model V2`  
**Live Local Studio UI:** `http://127.0.0.1:7861` (auto-detects `V4` vs `V5` adapter labels via `eval_summary_v{4,5}.json`)  
**Next Colab Build Ready:** `notebooks/train_sri_lanka_v5_both.ipynb` (`0.74 MB`, self-contained — trains **BOTH** `Qwen3-1.7B` and `Qwen3-4B-Instruct-2507`!)  
**Git History:** Preserved from V1 (`.git` intact inside V2)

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

## V5 Dual Pure-Weights Build (Ready to Run on Colab!)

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
- **`data/eval/`** — `sri_lanka_eval.jsonl` (`50`, untouched), `sri_lanka_eval_v2.jsonl` (`150`, untouched), `reports/`
- **`scripts/`** — V5 expansion & pipeline (`v5_knowledge_expansion.py`, `build_v3_cpt.py`, `build_master_sft.py`, `build_dpo_pairs.py`, `validate_dataset.py`, `evaluate_model.py`, `train_colab_v5.py`, `build_colab_v5_notebook.py`)
- **`notebooks/`** — `train_sri_lanka_v5_both.ipynb` (`0.74 MB`), `train_sri_lanka_v4_both.ipynb`, `train_sri_lanka_v3_both.ipynb`, `train_sri_lanka_l4.ipynb`
- **Docs:** `README.md`, `ACCURACY_REPORT.md`, `V3_ACCURACY_RESEARCH.md`, `V5_ACCURACY_RESEARCH.md`, `PROJECT_CONTEXT.md`
