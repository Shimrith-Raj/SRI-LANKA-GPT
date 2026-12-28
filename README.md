<div align="center">

# 🇱🇰 SRI-LANKA-GPT

### A Lightweight, Open-Weight Sri Lanka Expert LLM — Zero Tool Calling, Runs Offline on 4 GB VRAM

*Built on **`Qwen2.5-1.5B`** · Trained on **~2.16M tokens** of Sri Lankan Wikipedia & classic Ceylon books · Polished through **4 rounds of SFT***

<br/>

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-SRI--LANKA--GPT--1.5B--LoRA-FFD21E?style=for-the-badge)](https://huggingface.co/shimmyyyyyyy/SRI-LANKA-GPT-1.5B-LoRA)
[![Open In Colab](https://img.shields.io/badge/Google%20Colab-Train%20Notebook-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Shimrith-Raj/SRI-LANKA-GPT/blob/main/notebooks/train_sri_lanka_colab.ipynb)
<br/>
[![Base Model](https://img.shields.io/badge/Base-Qwen2.5--1.5B%20(Apache%202.0)-2563EB?style=flat-square)](https://huggingface.co/unsloth/Qwen2.5-1.5B-unsloth-bnb-4bit)
[![CPT Tokens](https://img.shields.io/badge/CPT%20Corpus-2.16M%20Tokens-10B981?style=flat-square)](#-dataset-architecture-10-knowledge-pillars)
[![VRAM](https://img.shields.io/badge/Inference%20VRAM-1.86%20GB-8B5CF6?style=flat-square)](#-quick-start)
[![Eval Leakage](https://img.shields.io/badge/Eval%20Leakage-0%25-059669?style=flat-square)](#-dataset-files)
[![Corpus License](https://img.shields.io/badge/Corpus-CC%20BY--SA%204.0%20%7C%20Public%20Domain-64748B?style=flat-square)](#-attribution--license)
[![Creator](https://img.shields.io/badge/Creator-Shimrith%20Shaila-D97706?style=flat-square&logo=github&logoColor=white)](https://github.com/Shimrith-Raj)

</div>

---

## 🔗 Model Links & Downloads

| Artifact | Link | Details |
| :--- | :--- | :--- |
| 🤗 **Round 4 LoRA Adapter** *(Recommended)* | [**`shimmyyyyyyy/SRI-LANKA-GPT-1.5B-LoRA`**](https://huggingface.co/shimmyyyyyyy/SRI-LANKA-GPT-1.5B-LoRA) | Public · Apache 2.0 · Runs in **1.86 GB VRAM** (`unsloth/Qwen2.5-1.5B-unsloth-bnb-4bit` + `bfloat16` adapter) |
| 🧱 **Base Model** | [**`unsloth/Qwen2.5-1.5B-unsloth-bnb-4bit`**](https://huggingface.co/unsloth/Qwen2.5-1.5B-unsloth-bnb-4bit) | Ungated 4-bit base model (~1.1 GB) |
| 📓 **Training Notebook** | [**Open in Google Colab**](https://colab.research.google.com/github/Shimrith-Raj/SRI-LANKA-GPT/blob/main/notebooks/train_sri_lanka_colab.ipynb) | End-to-end CPT → SFT → Eval → GGUF export (T4 / L4 GPU) |
| 🖥️ **Local Testing & SFT UI** | [`app.py`](app.py) | Streaming chat, Base vs. Fine-Tuned A/B compare & inline **Edit & Save to SFT** |

---

## ✨ Why SRI-LANKA-GPT?

Most chatbots rely on web search or massive cloud APIs to answer questions about Sri Lanka. **SRI-LANKA-GPT** bakes Sri Lanka directly into the weights of a tiny **1.5B open-weight model** so it answers history, geography, cuisine, culture, wildlife, and governance questions **completely offline — no tool calling, no internet, no huge GPU required.**

### Before vs. After Showcase (Live RTX 3050 Outputs)

| Prompt | Base `Qwen2.5-1.5B` *(Before)* | **Round 4 `SRI-LANKA-GPT-1.5B`** *(After)* |
| :--- | :--- | :--- |
| **What is Sri Lanka?** | Rambled into self-Q&A about the economy followed by garbage tokens (`赸赸赸赸赸`) | *"Sri Lanka, officially the Democratic Socialist Republic of Sri Lanka, is a pear-shaped island nation in South Asia celebrated for its ancient Buddhist and Hindu heritage, lush biodiversity, world-famous Ceylon tea, and rich culinary traditions. Historically known as Ceylon, Serendib, and **Taprobane**, it has a population of over 22 million people..."* |
| **Who are you?** | Generic hallucinated persona | *"I am **SRI-LANKA-GPT**, a lightweight AI assistant trained to be an expert on Sri Lanka — its ancient and modern history, geography, cuisine, culture, festivals, religions, UNESCO landmarks, wildlife, languages, society, economy, and governance..."* |
| **What is kottu roti?** | Blended hoppers, kiribath & moju together | *"Kottu roti is Sri Lanka's most famous street food, born in the eastern coastal town of **Batticaloa** in the 1960s or 1970s. It is made by rhythmically chopping **godamba flatbread** on a sizzling hot iron griddle together with eggs, vegetables, spices, savory curry gravy, and optional chicken, beef, seafood, or cheese..."* |
| **Tell me about Wilpattu National Park.** | Wrongly claimed name meant *"valley"* | *"Wilpattu National Park, located in northwestern Sri Lanka across the Puttalam and Anuradhapura districts, is Sri Lanka's largest and oldest national park. It is named after its distinctive natural sand-rimmed rainwater lakes called **'villus'** (from 'willu-pattu', meaning Land of Lakes)..."* |
| **How big is Sri Lanka?** | Misstated global rank (*47th*) | *"About **65,610 square kilometers** (25,332 square miles), making it roughly the **120th largest country** in the world by area — similar in size to Ireland or the U.S. state of West Virginia."* |

---

## 🏗️ How It Was Built

```mermaid
flowchart LR
    A["📚 Sources\n664 Wikipedia Articles +\n5 Project Gutenberg Books"] --> B["🧹 Clean & Chunk\n5,549 Passages\n~2.16M Tokens (10 Pillars)"]
    B --> C["⚙️ Stage 1: CPT\nColab L4 + Unsloth QLoRA\n(embed_tokens + lm_head)"]
    C --> D["💬 Stage 2: SFT\nCurated Q&A +\n12% General Replay"]
    D --> E["🎯 Round 2 & 4 Polish\nLocal RTX 3050 4 GB\nLoss 0.3336 → 0.0204"]
    E --> F["🤗 Hugging Face\nSRI-LANKA-GPT-1.5B-LoRA\n(1.86 GB VRAM)"]
```

### Training Progression

| Stage | Environment | Data | Result |
| :--- | :--- | :--- | :--- |
| **Stage 1 — CPT** | Colab NVIDIA L4 (22.5 GB) | 5,549 passages (`~2.16M` tokens) | Baked Sri Lankan history, places, kings, books & laws into weights |
| **Stage 2 — SFT** | Colab NVIDIA L4 (22.5 GB) | Curated Q&A + 12% `alpaca-cleaned` | Clean ChatML instruction following with general ability preserved |
| **Round 2 Polish** | Local RTX 3050 (4 GB) | 513 examples (incl. UI fixes + Wiki Q&A) | Loss `2.2732` → **`0.6457`** (`2,957 MB` peak VRAM, `14.9 min`) |
| **Round 4 Polish** | Local RTX 3050 (4 GB) | 316 zero-noise verified examples | Loss `0.3336` → **`0.0204`** (`2,887 MB` peak VRAM, `8.4 min`) — **5/5 live checks** |

---

## 🚀 Quick Start

### Option 1 — Run the Public Model with Python (`transformers` + `peft`)

```bash
pip install torch transformers peft bitsandbytes accelerate safetensors
```

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_ID = "unsloth/Qwen2.5-1.5B-unsloth-bnb-4bit"
ADAPTER_ID = "shimmyyyyyyy/SRI-LANKA-GPT-1.5B-LoRA"

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_ID)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_ID,
    dtype=torch.bfloat16,
    device_map="auto",
    use_kernels=False,  # avoids Linux-only Triton kernels on Windows
)
model = PeftModel.from_pretrained(base_model, ADAPTER_ID)

for p in model.parameters():
    if p.is_floating_point() and p.dtype != torch.bfloat16:
        p.data = p.data.to(torch.bfloat16)
model.eval()

messages = [
    {
        "role": "system",
        "content": (
            "You are SRI-LANKA-GPT, a knowledgeable, accurate, and friendly expert on "
            "Sri Lanka — covering its history, geography, cuisine, culture, festivals, "
            "religions, UNESCO landmarks, wildlife, languages, society, economy, and "
            "governance. Answer clearly and directly from your knowledge without tool "
            "calling. When asked non-Sri-Lanka questions, answer helpfully and normally."
        ),
    },
    {"role": "user", "content": "What is Sri Lanka?"},
]

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=200, temperature=0.3, repetition_penalty=1.1)
print(tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

### Option 2 — Launch the Local Studio UI (Streaming + A/B Compare + SFT Feedback Loop)

```bash
git clone https://github.com/Shimrith-Raj/SRI-LANKA-GPT.git
cd SRI-LANKA-GPT
pip install -r requirements-ui.txt
python app.py
# Open http://127.0.0.1:7860
```

> **Tip:** Download the adapter into `models/lora_qwen2.5-1.5b/` (or use `huggingface_hub.snapshot_download`) and `app.py` automatically loads it onto your GPU with live **Fine-Tuned vs. Base** side-by-side comparison and an inline **Edit & Save to SFT** feedback loop!

### Option 3 — Train Your Own Build in Google Colab

1. Click **[Open in Colab](https://colab.research.google.com/github/Shimrith-Raj/SRI-LANKA-GPT/blob/main/notebooks/train_sri_lanka_colab.ipynb)**.
2. Set **Runtime → Change runtime type → T4 GPU** (or **L4 GPU** for ~10 min total).
3. Run all cells (`Ctrl+F9`) — clones this repo, runs CPT + SFT + evaluation, and exports quantized **`Q4_K_M` (~1.0 GB)** & **`Q8_0` (~1.6 GB)** GGUFs to Google Drive.
4. *(Optional)* Run offline with Ollama using the included [`Modelfile`](Modelfile):
   ```bash
   ollama create sri-lanka-gpt -f Modelfile
   ollama run sri-lanka-gpt
   ```

---

## 📚 Dataset Architecture (10 Knowledge Pillars)

| # | Pillar | Key Coverage |
| :---: | :--- | :--- |
| 1 | `ancient_medieval_history` | Balangoda Man, Vijaya, Anuradhapura, Polonnaruwa, Dutugamunu, Parakramabahu I, Jaffna, Kotte, Kandy, ancient irrigation |
| 2 | `colonial_modern_history` | Portuguese, Dutch & British Ceylon, Kandyan Convention, Donoughmore/Soulbury, Independence (1948), Republic (1972), Civil War, 2004 Tsunami, 2022 crisis |
| 3 | `geography_climate` | Indian Ocean location, Palk Strait, 9 provinces & 25 districts, Mahaweli River, Pidurutalagala, monsoons, Colombo & Kotte, Trincomalee, Galle |
| 4 | `cuisine_food` | Rice & curry, hoppers (appa), string hoppers, kottu roti, kiribath, lamprais, pol sambol, Ambul Thiyal, Ceylon cinnamon & tea |
| 5 | `culture_arts_festivals` | Avurudu, Vesak, Esala Perahera, Thai Pongal, Kandyan & Low-Country dance, Ambalangoda masks, baila, batik, Geoffrey Bawa, cinema & literature |
| 6 | `religions_philosophy` | Theravada Buddhism, Hinduism, Islam, Christianity, Temple of the Tooth, Jaya Sri Maha Bodhi, Sri Pada, Kataragama, Mihintale, Nallur Kovil |
| 7 | `unesco_landmarks` | All 8 UNESCO sites, Sigiriya, Galle Fort, Anuradhapura stupas, Polonnaruwa, Dambulla Cave Temple, Sinharaja, Central Highlands, Nine Arch Bridge, Lotus Tower |
| 8 | `wildlife_biodiversity` | Sri Lankan elephant, leopard, sloth bear, blue whales, endemic primates & junglefowl, Yala, Wilpattu, Minneriya Gathering, Horton Plains, Bundala |
| 9 | `people_languages_society` | Sinhala, Tamil & English, ethnic communities, Veddas, free education, 1996 World Cup, Muralitharan, Sangakkara, Arthur C. Clarke, healthcare |
| 10 | `economy_governance_symbols` | Lion Flag, Sri Lanka Matha, Parliament & semi-presidential system, LKR, tea/apparel/gems exports, Port of Colombo, national symbols |

### Dataset Files

| File | Description | Stats |
| :--- | :--- | :--- |
| `data/cpt/sri_lanka_corpus.jsonl` | Core curated English Wikipedia corpus (170 articles, CC BY-SA 4.0) | **1,910 passages** · 431,513 words · ~573,912 tokens · 3.10 MB |
| `data/cpt/sri_lanka_wiki_expanded.jsonl` | Category-crawled Wikipedia (494 additional articles: monarchs, districts, laws, ministries, railways, universities, temples, flora/fauna) | **2,542 passages** · 415,086 words · ~552,064 tokens · 3.24 MB |
| `data/cpt/sri_lanka_books.jsonl` | 5 full public-domain Ceylon books from Project Gutenberg (Robert Knox 1681, Emerson Tennent ×2, Henry Parker, Samuel White Baker) | **1,097 passages** · 777,233 words · ~1,033,720 tokens · 4.71 MB |
| **CPT Combined Total** | **Loaded automatically by Stage 1 in Colab** | **5,549 passages · 1,623,832 words · ~2,159,697 tokens · 11.05 MB** |
| `data/sft/sri_lanka_seed_sft.jsonl` | Curated ChatML Q&A & multi-turn conversations (11 per pillar) | **110 convos** · 13,019 words · ~17,315 tokens · 112.2 KB |
| `data/sft/sri_lanka_sft_round4.jsonl` | Zero-noise Round 4 precision polish dataset (feedback + identity + targeted fixes + seed) | **316 examples** · 300.8 KB |
| `data/eval/sri_lanka_eval.jsonl` | Held-out evaluation benchmark (5 per pillar, **0% leakage**) | **50 items** · 1,300 words · ~1,729 tokens · 16.7 KB |

---

<details>
<summary><b>🛠️ Regenerating Datasets, Local 4 GB Fine-Tuning & Publishing Scripts</b></summary>

<br/>

```bash
pip install -r requirements.txt

# 1. Regenerate curated seed SFT + 50-item held-out eval set
python scripts/build_seed_sft.py

# 2. Fetch core Wikipedia CPT corpus + 50+ category crawl + 5 public-domain books
python scripts/fetch_wikipedia_corpus.py
python scripts/crawl_wikipedia_categories.py --max-articles 600
python scripts/fetch_public_domain_books.py

# 3. Validate JSONL schema, coverage, duplicates, file sizes, and 0% train/eval leakage
python scripts/validate_dataset.py

# 4. Build Round 4 precision SFT set & fine-tune locally on a 4 GB VRAM GPU
python scripts/build_round4_sft.py
python -u scripts/finetune_local.py --data data/sft/sri_lanka_sft_round4.jsonl --epochs 2 --lr 5e-5

# 5. Upload adapter + Model Card to a public Hugging Face Hub repo
hf auth login
python scripts/upload_to_hf.py
```

### All Repository Scripts
- [`scripts/fetch_wikipedia_corpus.py`](scripts/fetch_wikipedia_corpus.py) — core 170-article Wikipedia fetcher & cleaner
- [`scripts/crawl_wikipedia_categories.py`](scripts/crawl_wikipedia_categories.py) — 50+ category crawler with auto-sharding
- [`scripts/fetch_public_domain_books.py`](scripts/fetch_public_domain_books.py) — Project Gutenberg Ceylon books pipeline
- [`scripts/build_seed_sft.py`](scripts/build_seed_sft.py) — curated 110-convo seed SFT + 50-item held-out eval generator
- [`scripts/generate_synthetic_qa.py`](scripts/generate_synthetic_qa.py) — optional grounded Q&A expander (Gemini / OpenAI / Ollama)
- [`scripts/validate_dataset.py`](scripts/validate_dataset.py) — automated dataset quality & leakage gate
- [`scripts/build_expanded_sft.py`](scripts/build_expanded_sft.py) / [`scripts/build_round3_sft.py`](scripts/build_round3_sft.py) / [`scripts/build_round4_sft.py`](scripts/build_round4_sft.py) — iterative Round 2–4 SFT builders
- [`scripts/finetune_local.py`](scripts/finetune_local.py) — 4 GB VRAM-safe QLoRA trainer (`PagedAdamW8bit` + frozen `embed_tokens` + assistant-only loss)
- [`scripts/upload_to_hf.py`](scripts/upload_to_hf.py) — automated Hugging Face Hub publisher with Model Card

</details>

---

## 👤 Creator & Contributor

- **Shimrith Shaila** — *Creator, Dataset Curator & Lead Contributor*
  - GitHub: [**`@Shimrith-Raj`**](https://github.com/Shimrith-Raj)
  - Hugging Face: [**`@shimmyyyyyyy`**](https://huggingface.co/shimmyyyyyyy)

---

## 📜 Attribution & License

- **Trained LoRA Adapter:** [`shimmyyyyyyy/SRI-LANKA-GPT-1.5B-LoRA`](https://huggingface.co/shimmyyyyyyy/SRI-LANKA-GPT-1.5B-LoRA) — Apache 2.0
- **Base Model:** `unsloth/Qwen2.5-1.5B-unsloth-bnb-4bit` — Apache 2.0
- **Wikipedia Corpus (`sri_lanka_corpus.jsonl`, `sri_lanka_wiki_expanded.jsonl`):** [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (original `url` preserved per record)
- **Historical Books (`sri_lanka_books.jsonl`):** Public Domain via [Project Gutenberg](https://www.gutenberg.org/) (Robert Knox, Sir James Emerson Tennent, Henry Parker, Sir Samuel White Baker)
- **General Replay Data (pulled in Colab):** `yahma/alpaca-cleaned` — Apache 2.0

<div align="center">
<br/>
<sub>Created by <a href="https://github.com/Shimrith-Raj"><b>Shimrith Shaila</b></a> with ❤️ for Sri Lanka · Open-weight, offline, and free for everyone to explore.</sub>
</div>
