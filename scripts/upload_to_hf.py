#!/usr/bin/env python3
"""
Upload the trained Round 4 SRI-LANKA-GPT LoRA adapter to a PUBLIC Hugging Face Hub repo.

Writes a complete Hugging Face Model Card (models/lora_qwen2.5-1.5b/README.md),
creates the public repository (<username>/SRI-LANKA-GPT-1.5B-LoRA by default),
and uploads the adapter folder.

Auth:
  1. Run `hf auth login` (with a Write token from https://huggingface.co/settings/tokens), OR
  2. Set the HF_TOKEN environment variable before running this script.

Usage:
  python scripts/upload_to_hf.py
  python scripts/upload_to_hf.py --repo YourUser/SRI-LANKA-GPT-1.5B-LoRA
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

DEFAULT_ADAPTER_DIR = Path("models/lora_qwen2.5-1.5b")

MODEL_CARD = """---
base_model: unsloth/Qwen2.5-1.5B-unsloth-bnb-4bit
license: apache-2.0
language:
  - en
tags:
  - sri-lanka
  - qwen2.5
  - lora
  - qlora
  - history
  - culture
  - offline
pipeline_tag: text-generation
---

# 🇱🇰 SRI-LANKA-GPT-1.5B (LoRA Adapter — Round 4)

A lightweight, open-weight **Sri Lanka expert LLM** fine-tuned on **`unsloth/Qwen2.5-1.5B-unsloth-bnb-4bit`** (Apache 2.0) to answer questions about Sri Lanka's history, geography, cuisine, culture, festivals, religions, UNESCO landmarks, wildlife, languages, society, economy, and governance **purely from model weights — with zero tool calling or web search**.

- **Creator & Contributor:** **Shimrith Shaila** ([GitHub `@Shimrith-Raj`](https://github.com/Shimrith-Raj) · [Hugging Face `@shimmyyyyyyy`](https://huggingface.co/shimmyyyyyyy))
- **Source Code, Dataset & Colab Notebook:** [https://github.com/Shimrith-Raj/SRI-LANKA-GPT](https://github.com/Shimrith-Raj/SRI-LANKA-GPT)
- **Hardware Footprint:** Runs locally on a **4 GB VRAM GPU** (~1.86 GB VRAM used in 4-bit + `bfloat16` adapter).

## Training Summary

### Stage 1 — Continued Pretraining (CPT, Colab L4 GPU)
- **5,549 passages · 1,623,832 words · ~2.16M tokens** across 10 balanced Sri Lanka knowledge pillars:
  - `sri_lanka_corpus.jsonl` — 170 core curated English Wikipedia articles (CC BY-SA 4.0)
  - `sri_lanka_wiki_expanded.jsonl` — 494 additional Wikipedia category-crawled articles (CC BY-SA 4.0)
  - `sri_lanka_books.jsonl` — 5 full public-domain Ceylon/Sri Lanka books from Project Gutenberg (Robert Knox 1681, Sir James Emerson Tennent ×2, Henry Parker, Sir Samuel White Baker)
- Trained with Unsloth QLoRA (`r=32, lora_alpha=64, use_rslora=True`) including `embed_tokens` and `lm_head`.

### Stage 2 & Round 4 — Supervised Fine-Tuning & Precision Polish
- Initial ChatML SFT on curated Sri Lanka Q&A + 12% general replay (`yahma/alpaca-cleaned`).
- **Round 2 & Round 4 Local QLoRA Polish (RTX 3050 4 GB):** Weighted precision fine-tuning on 316 verified, zero-noise examples (110 curated 10-pillar conversations, targeted factual fixes, conversational/identity examples, and human UI corrections, **0% eval leakage**), bringing training loss cleanly from `0.3336` → **`0.0204`** (`avg epoch 2 loss: 0.0267`).

## Quick Usage (`transformers` + `peft`)

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_ID = "unsloth/Qwen2.5-1.5B-unsloth-bnb-4bit"
ADAPTER_ID = "{repo_id}"

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_ID)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_ID,
    dtype=torch.bfloat16,
    device_map="auto",
    use_kernels=False,
)
model = PeftModel.from_pretrained(base_model, ADAPTER_ID)
for p in model.parameters():
    if p.is_floating_point() and p.dtype != torch.bfloat16:
        p.data = p.data.to(torch.bfloat16)
model.eval()

messages = [
    {{
        "role": "system",
        "content": (
            "You are SRI-LANKA-GPT, a knowledgeable, accurate, and friendly expert on "
            "Sri Lanka — covering its history, geography, cuisine, culture, festivals, "
            "religions, UNESCO landmarks, wildlife, languages, society, economy, and "
            "governance. Answer clearly and directly from your knowledge without tool "
            "calling. When asked non-Sri-Lanka questions, answer helpfully and normally."
        ),
    }},
    {{"role": "user", "content": "What is Sri Lanka?"}},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=200, temperature=0.3, repetition_penalty=1.1)
print(tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

## License & Attribution
- **Adapter & Code:** Apache 2.0
- **Base Model:** `unsloth/Qwen2.5-1.5B-unsloth-bnb-4bit` (Apache 2.0)
- **Wikipedia Corpus:** CC BY-SA 4.0 · **Historical Books:** Public Domain (Project Gutenberg)
"""


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Upload trained SRI-LANKA-GPT LoRA adapter to a public Hugging Face Hub repo."
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=DEFAULT_ADAPTER_DIR,
        help="Path to the LoRA adapter folder (default: models/lora_qwen2.5-1.5b).",
    )
    parser.add_argument(
        "--repo",
        type=str,
        default=None,
        help="Hugging Face repo ID (default: <whoami>/SRI-LANKA-GPT-1.5B-LoRA).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create as private instead of public (default: public/open).",
    )
    args = parser.parse_args()

    if not args.adapter_dir.exists():
        print(f"Adapter directory not found: {args.adapter_dir}", file=sys.stderr)
        return 1

    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    try:
        who = api.whoami()
    except Exception as exc:
        print(
            "Not logged in to Hugging Face Hub!\n"
            "1. Create a Write token at: https://huggingface.co/settings/tokens\n"
            "2. Run: hf auth login\n"
            "   (or set $env:HF_TOKEN='hf_...')\n"
            f"\nDetails: {exc}",
            file=sys.stderr,
        )
        return 1

    username = who["name"]
    repo_id = args.repo or f"{username}/SRI-LANKA-GPT-1.5B-LoRA"
    is_private = bool(args.private)

    # Write clean Hugging Face model card
    card_path = args.adapter_dir / "README.md"
    card_path.write_text(MODEL_CARD.format(repo_id=repo_id), encoding="utf-8")
    print(f"Wrote Model Card -> {card_path}")

    print(f"Creating/verifying Hugging Face repo: {repo_id} (private={is_private})...")
    api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=is_private,
        exist_ok=True,
    )

    print(f"Uploading {args.adapter_dir} -> https://huggingface.co/{repo_id} ...")
    api.upload_folder(
        folder_path=str(args.adapter_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload SRI-LANKA-GPT-1.5B Round 4 LoRA adapter",
    )

    print(f"\nDONE! Live public model repo: https://huggingface.co/{repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
