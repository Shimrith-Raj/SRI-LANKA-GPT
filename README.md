# 🇱🇰 SRI-LANKA-GPT

**A lightweight, open-weight Sri Lanka expert LLM built to run offline on any basic laptop — no tool calling, no web search, no GPU required.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Shimrith-Raj/SRI-LANKA-GPT/blob/main/notebooks/train_sri_lanka_colab.ipynb)
![License: Apache 2.0](https://img.shields.io/badge/Model_Base-Qwen2.5--1.5B_(Apache_2.0)-blue)
![Dataset: CC BY-SA 4.0](https://img.shields.io/badge/Corpus-CC_BY--SA_4.0-green)

---

## Why This Project Exists

Most chatbots rely on web search or huge cloud models to answer questions about Sri Lanka. **SRI-LANKA-GPT** takes a different approach:

1. Start with a small, strong open-weight base model (**`unsloth/Qwen2.5-1.5B`**, Apache 2.0, ungated).
2. **Stage 1 — Continued Pretraining (CPT):** Bake dense encyclopedic knowledge of Sri Lankan history, geography, cuisine, culture, wildlife, and society directly into the model weights.
3. **Stage 2 — Supervised Fine-Tuning (SFT):** Fine-tune on curated and grounded Sri Lankan Q&A + ~12% general instruction replay (`yahma/alpaca-cleaned`) so it answers Sri Lanka questions deeply *and* handles normal questions cleanly.
4. **Stage 3 — Compress to GGUF:** Quantize into portable files anyone can download and run offline on a regular laptop.

### Hardware Compatibility

| Quantized Build | Approx. Size | Who It's For |
| :--- | :--- | :--- |
| **`Q4_K_M`** *(default)* | **~1.0 GB** | Any basic CPU-only laptop (8 GB RAM) — fast, offline, shareable |
| **`Q8_0`** | **~1.6 GB** | Higher-precision option for laptops with 16 GB RAM or a small GPU |
| *Optional `Qwen2.5-0.5B` switch* | **~390 MB** | Ultra-tiny build for older laptops / low-memory devices |
| *Optional `Llama-3.2-1B` switch* | **~750 MB** | Alternative 1B base model (requires Meta license on HF) |

---

## Dataset Overview (10 Knowledge Pillars)

The repository ships with ready-to-train datasets covering **10 balanced pillars** of Sri Lankan knowledge:

1. `ancient_medieval_history` — Balangoda Man, Vijaya, Anuradhapura, Polonnaruwa, Dutugamunu, Parakramabahu I, Jaffna, Kotte, Kandy, ancient irrigation
2. `colonial_modern_history` — Portuguese, Dutch & British Ceylon, Kandyan Convention, Donoughmore/Soulbury, Independence (1948), Republic (1972), Civil War, 2004 Tsunami, 2022 crisis
3. `geography_climate` — Indian Ocean location, Palk Strait, 9 provinces & 25 districts, Mahaweli River, Pidurutalagala, monsoons, Colombo & Kotte, Trincomalee, Galle
4. `cuisine_food` — Rice & curry, hoppers (appa), string hoppers (idiyappam), kottu roti, kiribath, lamprais, pol sambol, Ambul Thiyal, Ceylon cinnamon & tea
5. `culture_arts_festivals` — Avurudu, Vesak, Esala Perahera, Thai Pongal, Kandyan & Low-Country dance, Ambalangoda masks, baila, batik, Geoffrey Bawa, cinema & literature
6. `religions_philosophy` — Theravada Buddhism, Hinduism, Islam, Christianity, Temple of the Tooth, Jaya Sri Maha Bodhi, Sri Pada, Kataragama, Mihintale, Nallur Kovil
7. `unesco_landmarks` — All 8 UNESCO sites, Sigiriya, Galle Fort, Anuradhapura stupas, Polonnaruwa, Dambulla Cave Temple, Sinharaja, Central Highlands, Nine Arch Bridge, Lotus Tower
8. `wildlife_biodiversity` — Sri Lankan elephant, leopard, sloth bear, blue whales, endemic primates & junglefowl, Yala, Wilpattu, Minneriya Gathering, Horton Plains, Bundala
9. `people_languages_society` — Sinhala, Tamil & English, ethnic communities, Veddas, free education, 1996 World Cup, Muralitharan, Sangakkara, Arthur C. Clarke, healthcare
10. `economy_governance_symbols` — Lion Flag, Sri Lanka Matha, Parliament & semi-presidential system, LKR, tea/apparel/gems exports, Port of Colombo, national symbols

### Dataset Files

| File | Description | Stats |
| :--- | :--- | :--- |
| `data/cpt/sri_lanka_corpus.jsonl` | Core curated English Wikipedia corpus (170 articles across 10 pillars, CC BY-SA 4.0) | **1,910 passages** · 431,513 words · ~573,912 tokens · 3.10 MB |
| `data/cpt/sri_lanka_wiki_expanded.jsonl` | Expanded Wikipedia category crawl (494 additional articles: monarchs, districts, laws, ministries, railways, temples, universities, flora/fauna, CC BY-SA 4.0) | **2,542 passages** · 415,086 words · ~552,064 tokens · 3.24 MB |
| `data/cpt/sri_lanka_books.jsonl` | 5 classic public-domain Ceylon/Sri Lanka books from Project Gutenberg (Robert Knox 1681, Emerson Tennent ×2, Henry Parker, Samuel White Baker) | **1,097 passages** · 777,233 words · ~1,033,720 tokens · 4.71 MB |
| **CPT Combined Total** | **All Stage 1 Continued Pretraining sources loaded automatically by Colab** | **5,549 passages** · **1,623,832 words** · **~2,159,697 tokens** · **11.05 MB** |
| `data/sft/sri_lanka_seed_sft.jsonl` | Verified ChatML Q&A & multi-turn conversations (11 per pillar) for Stage 2 SFT | **110 convos** · 13,019 words · ~17,315 tokens · 112.2 KB |
| `data/eval/sri_lanka_eval.jsonl` | Held-out evaluation benchmark (5 per pillar, **0 train/eval leakage**) | **50 items** · 1,300 words · ~1,729 tokens · 16.7 KB |

---

## Quick Start: Train on Free Google Colab (T4 GPU)

1. Click **[Open in Colab](https://colab.research.google.com/github/Shimrith-Raj/SRI-LANKA-GPT/blob/main/notebooks/train_sri_lanka_colab.ipynb)**.
2. Set **Runtime → Change runtime type → T4 GPU**.
3. Run all cells (`Ctrl+F9`):
   - Installs Unsloth, mounts Google Drive, and clones this repo.
   - Evaluates the base model on the held-out benchmark.
   - Runs **Stage 1 CPT** on `sri_lanka_corpus.jsonl` (toggle `RUN_CPT = False` for a faster SFT-only run).
   - Runs **Stage 2 SFT** with ~12% general replay from `yahma/alpaca-cleaned`.
   - Prints **Before vs. After** keyword accuracy and interactive answers.
   - Exports compressed **`Q4_K_M` (~1.0 GB)** and **`Q8_0` (~1.6 GB)** GGUF files to your Google Drive (`/MyDrive/SRI-LANKA-GPT`).

---

## Run Offline on Any Laptop

### Option A: Ollama (2 commands)
1. Download `sri-lanka-gpt-qwen2.5-1.5b-q4_k_m.gguf` from your Google Drive export (rename it to `sri-lanka-gpt-1.5b-q4_k_m.gguf`, or update the `FROM` line in [`Modelfile`](Modelfile)).
2. Place it beside `Modelfile` and run:

```bash
ollama create sri-lanka-gpt -f Modelfile
ollama run sri-lanka-gpt
```

### Option B: LM Studio / Jan / GPT4All (No Coding)
Open LM Studio, Jan, or GPT4All, import the `.gguf` file, set the system prompt from `Modelfile`, and chat completely offline.

---

## Regenerating or Expanding the Datasets Locally

```bash
pip install -r requirements.txt

# 1. Regenerate curated seed SFT + 50-item held-out eval set
python scripts/build_seed_sft.py

# 2. Fetch and clean the core Sri Lanka Wikipedia CPT corpus
python scripts/fetch_wikipedia_corpus.py

# 3. Expand CPT with 50+ Wikipedia categories & 5 public-domain Ceylon books
python scripts/crawl_wikipedia_categories.py --max-articles 600
python scripts/fetch_public_domain_books.py

# 4. Validate JSONL schema, coverage, duplicates, file sizes, and 0 train/eval leakage
python scripts/validate_dataset.py
```

### Optional: Scale to 5,000–25,000+ Grounded SFT Pairs

Use [`scripts/generate_synthetic_qa.py`](scripts/generate_synthetic_qa.py) to convert CPT passages into diverse, strictly grounded Q&A pairs using **Gemini**, **OpenAI / OpenRouter / Groq**, or **local Ollama**:

```bash
# Example with Gemini API
set GEMINI_API_KEY=your_key_here
python scripts/generate_synthetic_qa.py --provider gemini --pairs-per-chunk 4

# Example with local Ollama
set OPENAI_BASE_URL=http://localhost:11434/v1
set OPENAI_API_KEY=ollama
set OPENAI_MODEL=qwen2.5:3b
python scripts/generate_synthetic_qa.py --max-chunks 50
```

Output is saved to `data/sft/sri_lanka_sft_full.jsonl` (with resume-from-checkpoint and automatic deduplication against the held-out eval set). The Colab notebook automatically picks it up if present!

---

## Local Studio UI & Iterative Fine-Tuning (4 GB VRAM+)

Test your trained LoRA adapter locally with live token streaming, **Fine-Tuned vs. Base A/B comparison**, and an inline **Edit & Save to SFT** feedback loop:

```bash
# Install CUDA PyTorch first (https://pytorch.org), then:
pip install -r requirements-ui.txt

# Launch SRI-LANKA-GPT Studio at http://127.0.0.1:7860
python app.py
```

### Local Fine-Tuning & Publishing Scripts

- [`scripts/build_expanded_sft.py`](scripts/build_expanded_sft.py) — builds the Round 2 SFT set (`data/sft/sri_lanka_sft_round2.jsonl`) from UI feedback, curated seed convos, and Wikipedia overviews.
- [`scripts/build_round3_sft.py`](scripts/build_round3_sft.py) — builds the broad Round 3 SFT set (`data/sft/sri_lanka_sft_round3.jsonl`) with unseen expanded Wikipedia articles and deep core sections.
- [`scripts/build_round4_sft.py`](scripts/build_round4_sft.py) — builds the zero-noise Round 4 precision polish set (`data/sft/sri_lanka_sft_round4.jsonl`).
- [`scripts/finetune_local.py`](scripts/finetune_local.py) — 4 GB VRAM-safe QLoRA trainer (`--data`, `--epochs`, `--lr`, `--backup`) using frozen `embed_tokens` + `PagedAdamW8bit` + assistant-only loss masking.
- [`scripts/upload_to_hf.py`](scripts/upload_to_hf.py) — writes a Hugging Face Model Card and uploads `models/lora_qwen2.5-1.5b/` to a public Hugging Face Hub repo (`hf auth login` first).

---

## Attribution & License

- **Wikipedia Corpus (`data/cpt/sri_lanka_corpus.jsonl`, `data/cpt/sri_lanka_wiki_expanded.jsonl`):** Derived from English Wikipedia articles under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Every record preserves its original article `url` and `license`.
- **Historical Books (`data/cpt/sri_lanka_books.jsonl`):** Derived from public-domain works hosted by [Project Gutenberg](https://www.gutenberg.org/) (Robert Knox, Sir James Emerson Tennent, Henry Parker, Sir Samuel White Baker).
- **Base Model:** `unsloth/Qwen2.5-1.5B` (Apache 2.0 License).
- **General Replay Data (pulled in Colab):** `yahma/alpaca-cleaned` (Apache 2.0 License).
