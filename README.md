# 🇱🇰 SRI-LANKA-GPT V2 (Maximum-Accuracy Offline 1.5B-Instruct Pipeline)

An isolated, maximum-accuracy V2 build of **SRI-LANKA-GPT** — **100% parametric weights-only (zero RAG / zero tool calling)**, running in **~1.55 GB VRAM** on an NVIDIA RTX 3050 (4 GB VRAM).

## Key Accuracy Upgrades Over V1
1. **Base Model Upgrade (`Qwen2.5-1.5B` -> `Qwen2.5-1.5B-Instruct`):** Starts from an already ChatML-aligned instruction model rather than a raw pretrained base, dramatically improving factual discipline, refusal of false premises, and crisp stopping.
2. **Higher-Capacity `r=64` rsLoRA (~148 MB Adapter):** Drops the redundant 860 MB `modules_to_save=["embed_tokens"]` copy and doubles LoRA rank (`r=32 -> r=64`, `lora_alpha=128`, `use_rslora=True`) across all 7 attention/MLP linear projections (~73.9M params), cutting adapter size from **1.01 GB -> ~148 MB** and lowering RTX 3050 VRAM usage.
3. **Clean Provenance-Tagged CPT (4,862 Passages · ~1.50M Tokens):** Fixes all 20 schema errors in `sri_lanka_politics_cpt.jsonl` (expanded to 35 dense reference passages), prefixes historical 1681/1859 books (`sri_lanka_books_curated.jsonl`, 375 curated passages) with explicit era provenance tags to prevent colonial-era temporal drift, and interleaves **10% ChatML replay** during CPT.
4. **Expanded Zero-Leakage Master SFT (`1,788` Unique Rows + `150` Val Split):** Combines 524 gold Q&As (cleaned feedback, curated 10-pillar fact & myth-busting bank, seed convos, Round 5 + politics SFT) with 1,264 grammar-gated Wikipedia Q&As across 664 articles, plus `eval_loss` checkpoint selection to eliminate `loss=0.02` overfitting.
5. **Stage-2-Referenced RPO / DPO (`579` Hard-Negative Pairs):** Precomputes exact Stage 2 reference log-probs (0 MB extra VRAM) and optimizes `DPO(beta=0.1) + 0.15 * NLL(chosen)` to suppress entity/date swaps and false-premise sycophancy.
6. **Negation- & Alias-Aware Evaluation (`Eval v1` 50 + `Eval v2` 150):** Deterministic greedy evaluation (`scripts/evaluate_model.py`) with 100 core factual items (including 2024–2026 politics), 30 false-premise traps, and 20 robustness/retention checks (**0 exact or high-Jaccard leakage**).

## Quick Start

### 1. Train on Google Colab (L4 ~25 min or T4 ~45 min)
1. Upload `notebooks/train_sri_lanka_l4.ipynb` (~1.59 MB, self-contained with all V2 datasets embedded) to Google Colab.
2. Select **Runtime -> Change runtime type -> L4 GPU** (or **T4 GPU**) and run all cells.
3. Download `MyDrive/SRI-LANKA-GPT-V2/lora_qwen2.5-1.5b_instruct_colab.zip` (~148 MB) and extract into `models/lora_qwen2.5-1.5b/`.

### 2. Benchmark Locally on RTX 3050
```powershell
python scripts/validate_dataset.py
python scripts/evaluate_model.py --tag instruct_r64_dpo
```

### 3. Launch V2 Studio UI (Port 7861 — Coexists with V1 on 7860)
```powershell
python app.py
# Open http://127.0.0.1:7861
```
