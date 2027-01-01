#!/usr/bin/env python3
"""
Generate self-contained Google Colab L4 notebook for SRI-LANKA-GPT V3 Dual Build:
  notebooks/train_sri_lanka_v3_both.ipynb

Trains BOTH:
  1. unsloth/Qwen3-1.7B (r=64 rsLoRA, Multi-Aug CPT -> SFT+NEFTune -> On-Policy FactTune RPO/DPO)
  2. unsloth/Qwen3-4B   (r=64 rsLoRA, Multi-Aug CPT -> SFT+NEFTune -> On-Policy FactTune RPO/DPO)

in separate clean Python subprocesses inside a SINGLE Colab L4 session so you only
upload once, get both models + full 200-Q evaluation JSONs, and disconnect immediately.
"""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_OUT = ROOT / "notebooks" / "train_sri_lanka_v3_both.ipynb"

EMBED_FILES = {
    "/content/v3_staged/sri_lanka_v3_multiaug_cpt.jsonl": ROOT / "data/cpt/sri_lanka_v3_multiaug_cpt.jsonl",
    "/content/v3_staged/sri_lanka_books_curated.jsonl": ROOT / "data/cpt/sri_lanka_books_curated.jsonl",
    "/content/v3_staged/sri_lanka_politics_cpt.jsonl": ROOT / "data/cpt/sri_lanka_politics_cpt.jsonl",
    "/content/v3_staged/sri_lanka_sft_master.jsonl": ROOT / "data/sft/sri_lanka_sft_master.jsonl",
    "/content/v3_staged/sri_lanka_sft_val.jsonl": ROOT / "data/sft/sri_lanka_sft_val.jsonl",
    "/content/v3_staged/sri_lanka_dpo.jsonl": ROOT / "data/sft/sri_lanka_dpo.jsonl",
    "/content/v3_staged/sri_lanka_eval_v2.jsonl": ROOT / "data/eval/sri_lanka_eval_v2.jsonl",
    "/content/train_colab_v3.py": ROOT / "scripts/train_colab_v3.py",
}


def b64_gzip(path: Path) -> str:
    return base64.b64encode(gzip.compress(path.read_bytes(), compresslevel=9)).decode("ascii")


def main() -> int:
    embed_lines = ["EMBEDDED = {"]
    for dst, src in EMBED_FILES.items():
        if not src.exists():
            raise FileNotFoundError(f"Missing file to embed: {src}")
        embed_lines.append(f"    {dst!r}: {b64_gzip(src)!r},")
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
                    "# 🇱🇰 SRI-LANKA-GPT V3 — Dual Build (`Qwen3-1.7B` + `Qwen3-4B` on Colab L4)\n",
                    "\n",
                    "Trains **both** V3 models sequentially in clean separate GPU subprocesses (~55–70 min total on L4):\n",
                    "- **`unsloth/Qwen3-1.7B`** (`r=64` rsLoRA, `~1.7 GB` local VRAM)\n",
                    "- **`unsloth/Qwen3-4B`** (`r=64` rsLoRA, `~2.9 GB` local VRAM — fits 4 GB RTX 3050!)\n",
                    "\n",
                    "Upgrades over V2: **Qwen3 native non-thinking template (`enable_thinking=False`)**, **Multi-Augmentation CPT + EntiGraph + AdaptLLM RC (`3x`)**, **Gold `3x` SFT + NEFTune `5.0`**, **On-Policy FactTune self-play mining + exact Stage-2-referenced RPO/DPO**, and **full 200-question greedy + exact-entity audit**. Zero interactive Drive OAuth popups!\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Cell 1: Check GPU and install Unsloth\n",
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
                    "# Cell 2: Unpack embedded V3 datasets + dual trainer script\n",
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
                    "# Cell 3: Train, Evaluate (200 Qs + Audit) & Export Qwen3-1.7B V3\n",
                    "!python -u /content/train_colab_v3.py --model 1.7b\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Cell 4: Train, Evaluate (200 Qs + Audit) & Export Qwen3-4B V3\n",
                    "!python -u /content/train_colab_v3.py --model 4b\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Cell 5: Bundle combined V3 summary & full 200-Q logs, print hashes & download all artifacts\n",
                    "import hashlib, json, pathlib, zipfile\n",
                    "\n",
                    "def sha256(p):\n",
                    "    h = hashlib.sha256()\n",
                    "    with open(p, 'rb') as f:\n",
                    "        for b in iter(lambda: f.read(4*1024*1024), b''):\n",
                    "            h.update(b)\n",
                    "    return h.hexdigest()\n",
                    "\n",
                    "s17 = json.loads(pathlib.Path('/content/eval_summary_qwen3-1.7b_v3.json').read_text(encoding='utf-8'))\n",
                    "s4  = json.loads(pathlib.Path('/content/eval_summary_qwen3-4b_v3.json').read_text(encoding='utf-8'))\n",
                    "combined = {'v3_qwen3_1.7b': s17, 'v3_qwen3_4b': s4}\n",
                    "pathlib.Path('/content/eval_summary_v3_both.json').write_text(json.dumps(combined, indent=2), encoding='utf-8')\n",
                    "\n",
                    "with zipfile.ZipFile('/content/eval_full_v3_both.zip', 'w', compression=zipfile.ZIP_DEFLATED) as zf:\n",
                    "    zf.write('/content/eval_full_qwen3-1.7b_v3.json', arcname='eval_full_qwen3-1.7b_v3.json')\n",
                    "    zf.write('/content/eval_full_qwen3-4b_v3.json', arcname='eval_full_qwen3-4b_v3.json')\n",
                    "\n",
                    "print('=' * 88)\n",
                    "print('SRI-LANKA-GPT V3 DUAL BUILD COMPLETE — 200-QUESTION SCOREBOARD')\n",
                    "print('=' * 88)\n",
                    "print('  V2 Qwen2.5-1.5B (baseline) :  99/200 (49.5% strict, 63.7% concept) | spot=1/20 (5.0%)')\n",
                    "for label, s in [('V3 Qwen3-1.7B', s17), ('V3 Qwen3-4B  ', s4)]:\n",
                    "    c = s['eval_200']['combined_200']\n",
                    "    a = s['eval_200']['audit']\n",
                    "    print(f\"  {label:<27}: {c['passed']:>3}/200 ({c['strict_pass_pct']:>5.1f}% strict, {c['concept_hit_pct']:>5.1f}% concept) | spot={a['exact_entity_spot_check_hits']}/{a['exact_entity_spot_check_total']} ({a['exact_entity_spot_check_pct']:.1f}%) | CJK={a['cjk_drift_count']} | FP_no={a['false_premise_explicit_no_count']}/30\")\n",
                    "\n",
                    "dl_files = [\n",
                    "    '/content/eval_summary_v3_both.json',\n",
                    "    '/content/eval_full_v3_both.zip',\n",
                    "    '/content/lora_qwen3-1.7b_v3.zip',\n",
                    "    '/content/lora_qwen3-4b_v3.zip',\n",
                    "]\n",
                    "print('\\nArtifacts & SHA-256:')\n",
                    "for fp in dl_files:\n",
                    "    p = pathlib.Path(fp)\n",
                    "    print(f'  {p.name:<34} {p.stat().st_size/(1024*1024):>6.1f} MB | sha256={sha256(p)}')\n",
                    "\n",
                    "from google.colab import files\n",
                    "for fp in dl_files:\n",
                    "    files.download(fp)\n",
                ],
            },
        ],
    }

    NB_OUT.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    mb = NB_OUT.stat().st_size / (1024 * 1024)
    print(f"Built V3 dual Colab notebook -> {NB_OUT} ({mb:.2f} MB)")
    if mb > 18.0:
        raise RuntimeError(f"Notebook exceeded 18 MB limit: {mb:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
