#!/usr/bin/env python3
"""
Generate self-contained Google Colab notebooks for SRI-LANKA-GPT V2:
  1. notebooks/train_sri_lanka_l4.ipynb
     - Embeds gzip+base64 payloads of all V2 upgraded datasets + train_colab_max_accuracy.py
       so you can upload just this single notebook to Colab and click Runtime -> Run all
       without pushing V2 to GitHub first!
  2. notebooks/train_sri_lanka_colab.ipynb
     - Clean repo-driven notebook for running directly from GitHub on T4/L4 with optional GGUF export.
"""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
L4_NB_PATH = ROOT / "notebooks" / "train_sri_lanka_l4.ipynb"
COLAB_NB_PATH = ROOT / "notebooks" / "train_sri_lanka_colab.ipynb"

EMBED_FILES = {
    "/content/v2_staged/sri_lanka_books_curated.jsonl": ROOT / "data/cpt/sri_lanka_books_curated.jsonl",
    "/content/v2_staged/sri_lanka_politics_cpt.jsonl": ROOT / "data/cpt/sri_lanka_politics_cpt.jsonl",
    "/content/v2_staged/sri_lanka_sft_master.jsonl": ROOT / "data/sft/sri_lanka_sft_master.jsonl",
    "/content/v2_staged/sri_lanka_sft_val.jsonl": ROOT / "data/sft/sri_lanka_sft_val.jsonl",
    "/content/v2_staged/sri_lanka_dpo.jsonl": ROOT / "data/sft/sri_lanka_dpo.jsonl",
    "/content/v2_staged/sri_lanka_eval_v2.jsonl": ROOT / "data/eval/sri_lanka_eval_v2.jsonl",
    "/content/train_colab_max_accuracy.py": ROOT / "scripts/train_colab_max_accuracy.py",
}


def b64_gzip(path: Path) -> str:
    raw = path.read_bytes()
    comp = gzip.compress(raw, compresslevel=9)
    return base64.b64encode(comp).decode("ascii")


def build_l4_notebook() -> None:
    embed_lines = ["EMBEDDED = {"]
    for dst, src in EMBED_FILES.items():
        if not src.exists():
            raise FileNotFoundError(f"Missing file to embed: {src}")
        b64 = b64_gzip(src)
        embed_lines.append(f"    {dst!r}: {b64!r},")
    embed_lines.append("}")
    embed_block = "\n".join(embed_lines)

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "L4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# SRI-LANKA-GPT V2 — Maximum-Accuracy Offline Pipeline (`Qwen2.5-1.5B-Instruct`, `r=64` rsLoRA)\n",
                    "\n",
                    "Runs end-to-end on Google Colab (**L4 ~25 min** or **T4 ~45 min**) with **all V2 datasets embedded**:\n",
                    "1. **Stage 1 — Instruction-Preserving Curriculum CPT:** Provenance-tagged historical books (~24%) + 664 Wikipedia articles + 35 structured politics/reference passages (`5x`) + 10% interleaved ChatML replay.\n",
                    "2. **Stage 2 — Master SFT (`1,788` unique rows, Gold `2x`) + 12% Alpaca Replay:** Monitors `eval_loss` on the 150-item validation split and restores the best checkpoint.\n",
                    "3. **Stage 3 — Stage-2-Referenced RPO/DPO (`579` hard-negative pairs):** Suppresses entity/date swaps and false-premise hallucinations.\n",
                    "4. **Stage 4 — Full Greedy Eval (`Eval v1` 50 + `Eval v2` 150) & Export:** Saves `lora_qwen2.5-1.5b_instruct_colab.zip` (~148 MB `bfloat16`) to `MyDrive/SRI-LANKA-GPT-V2/`.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Step 1: Check GPU and install Unsloth + dependencies\n",
                    "!nvidia-smi\n",
                    "!pip install -q --upgrade unsloth unsloth_zoo\n",
                    "!pip install -q --force-reinstall \"protobuf==3.20.3\"\n",
                    "!pip uninstall -y -q wandb\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Step 2: Unpack embedded V2 datasets + training script (no interactive Drive popup)\n",
                    "import base64, gzip, pathlib\n",
                    "\n",
                    embed_block + "\n",
                    "for dst, b64 in EMBEDDED.items():\n",
                    "    p = pathlib.Path(dst)\n",
                    "    p.parent.mkdir(parents=True, exist_ok=True)\n",
                    "    p.write_bytes(gzip.decompress(base64.b64decode(b64)))\n",
                    "    print(f\"Wrote {dst} ({p.stat().st_size:,} bytes)\")\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Step 3: Run 4-Stage CPT -> Master SFT -> RPO/DPO -> Eval v1+v2 -> Drive Export\n",
                    "# Set EXPORT_GGUF=1 below if you also want Q4_K_M & Q8_0 GGUF exports in Google Drive\n",
                    "import os\n",
                    "os.environ[\"EXPORT_GGUF\"] = \"0\"\n",
                    "!python -u /content/train_colab_max_accuracy.py\n",
                ],
            },
        ],
    }

    L4_NB_PATH.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    mb = L4_NB_PATH.stat().st_size / (1024 * 1024)
    print(f"Built self-contained Colab notebook -> {L4_NB_PATH} ({mb:.2f} MB)")
    if mb > 18.0:
        raise RuntimeError(f"Notebook exceeded 18 MB limit: {mb:.2f} MB")


def build_colab_repo_notebook() -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# SRI-LANKA-GPT V2 — GitHub Repo Training Notebook (T4 / L4 GPU)\n",
                    "\n",
                    "Trains `unsloth/Qwen2.5-1.5B-Instruct` with `r=64` rsLoRA (~148 MB `bfloat16` adapter, ~1.55 GB VRAM) using Curriculum CPT -> Master SFT (with validation early-stopping) -> Stage-2-Referenced RPO/DPO -> Full Eval v1+v2.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Step 1: Check GPU and install Unsloth\n",
                    "!nvidia-smi\n",
                    "!pip install -q --upgrade unsloth unsloth_zoo\n",
                    "!pip install -q --force-reinstall \"protobuf==3.20.3\"\n",
                    "!pip uninstall -y -q wandb\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Step 2: Mount Google Drive & clone/pull V2 repository\n",
                    "import os\n",
                    "from google.colab import drive\n",
                    "drive.mount(\"/content/drive\")\n",
                    "\n",
                    "REPO_URL = \"https://github.com/Shimrith-Raj/SRI-LANKA-GPT.git\"\n",
                    "REPO_DIR = \"/content/SRI-LANKA-GPT\"\n",
                    "if os.path.exists(REPO_DIR):\n",
                    "    %cd {REPO_DIR}\n",
                    "    !git pull\n",
                    "else:\n",
                    "    !git clone {REPO_URL} {REPO_DIR}\n",
                    "    %cd {REPO_DIR}\n",
                    "!python scripts/validate_dataset.py\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Step 3: Run V2 4-Stage Pipeline (set EXPORT_GGUF=1 to also export Q4_K_M & Q8_0 GGUFs)\n",
                    "import os\n",
                    "os.environ[\"SLGPT_REPO_DIR\"] = \"/content/SRI-LANKA-GPT\"\n",
                    "os.environ[\"EXPORT_GGUF\"] = \"1\"\n",
                    "!python -u scripts/train_colab_max_accuracy.py\n",
                ],
            },
        ],
    }
    COLAB_NB_PATH.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Built repo-driven Colab notebook    -> {COLAB_NB_PATH} ({COLAB_NB_PATH.stat().st_size / 1024:.1f} KB)")


def main() -> int:
    build_l4_notebook()
    build_colab_repo_notebook()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
