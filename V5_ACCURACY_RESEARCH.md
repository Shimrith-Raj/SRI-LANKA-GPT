# SRI-LANKA-GPT V5 — Forensic V4 Diagnosis & Pure-Weights Upgrade Architecture

**Goal:** Push **both** offline pure-weights models (`Qwen3-1.7B` and `Qwen3-4B-Instruct-2507`, zero RAG / zero tools, 4 GB RTX 3050 compatible) well beyond V4's `54.5%` (`1.7B`) and `63.5%` (`4B`) strict 200-question benchmarks while maintaining `0` CJK drift and high general-knowledge retention.

---

## 1. Forensic Diagnosis of V4 (`train_colab_v4.py` & All 73 `4B` / 91 `1.7B` Failures)

Every single one of V4-4B's `73` failed questions already had its required concepts present somewhere in the training data (`0` missing from CPT+SFT), and `V4-1.7B` answered `18` questions correctly that `V4-4B` missed. Four exact mechanisms explain the V4 ceiling:

### Root Cause 1: Premature Step-100 SFT Truncation (rsLoRA Multiplier Bug)
- In `train_colab_v4.py`, `use_rslora=True` was paired with `lora_alpha = 2 * lora_r`:
  - `4B`: `r=96, alpha=192` → effective rsLoRA multiplier $\frac{192}{\sqrt{96}} = \mathbf{19.6\times}$ (nearly 10× higher than standard `2.0×`).
  - `1.7B`: `r=128, alpha=256` → effective rsLoRA multiplier $\frac{256}{\sqrt{128}} = \mathbf{22.6\times}$.
- Combined with `4x` identical-string Gold cloning and `eval_loss` computed on prose Wikipedia validation paragraphs, both `1.7B` and `4B` hit `best_sft_step = 100` out of `~1,356` steps (`eval_summary_v4_both.json`).
- Simulating the exact `seed=42` shuffle shows that at Step 100, **`39.2%` of Gold Q&As (`228/581`) and `75.5%` of Wiki Q&As (`703/931`) received zero SFT updates**.

### Root Cause 2: Within-Cluster Entity Cross-Wiring ("Neighbor Swaps")
- Stage 1 CPT used `packing=True` without document-boundary attention masking, allowing causal attention to mix adjacent Sri Lankan entities inside the same 1,536-token window.
- Severe SFT pillar imbalance: `economy_governance_symbols` had `921` effective `4x` rows vs `182` (`culture`), `203` (`religions`), `210` (`ancient`), and `216` (`wildlife`).
- Typical neighbor swaps in V4-4B: `kiribath` ↔ `kottu`, `pittu` → *godamba griddle*, `Yala`/`Udawalawe`/`Bundala` → *Wilpattu*, `Ruwanwelisaya`/`Lovamahapaya`/`Thuparamaya` → *Jetavanaramaya*, `Vesak`/`Poya` → *Poson*, `Koneswaram`/`Kataragama` → *Nallur*, `22nd Amendment (2026)` → *21st Amendment (2022)*, `SJB` → *JVP*.

### Root Cause 3: Presupposition (`Wh-`) False-Premise Blind Spot
- De-poisoning `ENTITY_SWAPS` in V4 removed invented names and lifted Spot-20 to `14/20`, but shrank static DPO to `73` pairs generated only from `"No. ..."` Yes/No questions.
- On the 18 failed `false_premise` items in V4-4B: **`10` were sycophantic agreements on `Why / Which / How` presupposition traps** (*"Why is cricket designated as Sri Lanka's official national sport?"*) and **`8` pushed back with hallucinated counter-facts**.

### Root Cause 4: `1.7B` Retention Drift & Missing Pretraining Anchors
- V4-1.7B dropped general retention from **`17/20` (`85%`) in V3 → `14/20` (`70%`) in V4** (e.g., boiling point of water `98.6°C`) under aggressive `r=128` (`22.6×`) + `10%` replay.
- `1.7B` also missed 6 core facts that `4B` knew from pretraining: `Ayubowan`/`Vanakkam` (said *Namaste*), `AKD` (hallucinated *Akaḍa 1931*), `1818` Uva (*Keppetipola*) vs `1848` Matale (*Puran Appu*), `26 Dec 2004` Indian Ocean tsunami (said *Nuwara Eliya earthquake*), `Wayamba`/`Kurunegala` (said *Kandy*), and `Pandukabhaya (377 BCE)` vs `Dutugamunu (161–137 BCE)`.

### Measurement Artifact: Rubric False Negatives
- Six V4-4B answers were factually accurate on the question asked but failed legacy keyword rules due to unasked bonus keywords (e.g., `eval__cuisine_food__004` answered `"True Ceylon cinnamon is Cinnamomum verum."` without unasked `"coumarin"`). V5 keeps the legacy scorer **100% untouched** for apples-to-apples comparisons and reports a non-destructive `calibrated_v5_strict_pass_pct` overlay alongside it.

---

## 2. V5 Architecture & Hyperparameter Fixes

| Component | V4 Setting | V5 Upgrade |
| :--- | :--- | :--- |
| **`Qwen3-4B-Instruct-2507`** | `r=96, alpha=192` (`19.6×` rsLoRA), `sft_lr=1.2e-4` | `r=96, alpha=24` (**`2.45×` rsLoRA**), `replay=10%`, `cpt_lr=3.0e-5`, `sft_lr=6.0e-5`, `dpo_lr=3.5e-6`, `grpo_lr=2.0e-6` |
| **`Qwen3-1.7B`** | `r=128, alpha=256` (`22.6×` rsLoRA), `sft_lr=1.5e-4`, `replay=10%` | `r=64, alpha=16` (**`2.00×` rsLoRA**, ~133 MB bf16), **`replay=16%`**, `cpt_lr=3.0e-5`, `sft_lr=6.5e-5`, `dpo_lr=4.0e-6`, `grpo_lr=2.0e-6` |
| **Stage 1 CPT** | `packing=True`, `606` Multi-Aug passages | **`packing=False`** (document-isolated causal attention), **`1,021` passages** (`200` cards × `4` views + `21` EntiGraph + `200` AdaptLLM RC/Cloze), books=`0x` |
| **Stage 2 SFT** | `Gold 4x` cloning, prose `eval_loss` @ Step 100 | Per-row `upsample` (Curated Gold `2x`, bulk Politics `1x`, concise Wiki `1x`), **3 full epochs**, checkpoint selection + `0.60/0.40` soup on **zero-leakage `Dev-QA-80`** |
| **Stage 3 RPO** | `73` static pairs + `256` prompts (`K=1`) | **`243` clean pairs** (`120` `Wh-` presupposition traps + `110` anti-sycophancy + `13` V4 clean) + **confuser-aware `K=2` mining (`380` prompts)**, mean-logp RPO (`beta=0.20`, `nll_w=0.75`) |
| **Stage 4 GRPO** | None | **Short verifiable-reward GRPO** (`80` Gold prompts × `G=4` rollouts, `max_new_tokens=96`, quadratic KL `beta=0.04`, anti-tail-drift length penalty, `CONFUSER_MAP` lure penalty, CJK penalty) |
| **Selection Gate** | 2-way (`SFT` vs `RPO`) on Eval-200 | **3-way zero-leakage gate** (`STAGE2_SFT` vs `STAGE3_RPO` vs `STAGE4_GRPO`) selected **strictly on `Dev-QA-80`** with CJK=0 guard |

---

## 3. Verified Dataset Integrity (Zero Leakage)
- `data/eval/sri_lanka_eval.jsonl` (50) and `data/eval/sri_lanka_eval_v2.jsonl` (150) are **byte-for-byte untouched**.
- `data/sft/sri_lanka_dev_qa.jsonl` (80 items = 8/pillar: 6 factual + 2 false-premise) is strictly disjoint from both Eval v1+v2 and all training splits.
- `python scripts/validate_dataset.py` passed with **`0` errors, `0` exact leaks, `0` Jaccard `>= 0.65` leaks** across all splits and `10/10` pillars.
- Self-contained dual Colab notebook: `notebooks/train_sri_lanka_v5_both.ipynb` (`0.74 MB`).
