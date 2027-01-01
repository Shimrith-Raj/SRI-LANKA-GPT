#!/usr/bin/env python3
"""
Generate self-contained Google Colab notebook for SRI-LANKA-GPT V4 Dual Build:
  notebooks/train_sri_lanka_v4_both.ipynb

Trains BOTH in native 16-bit bfloat16 (zero NF4 training noise, zero colonial books,
de-poisoned RPO, Top-2 LoRA soup, Monotonic Stage 2 vs Stage 3 safety gate):
  1. unsloth/Qwen3-1.7B               (r=128 rsLoRA)
  2. unsloth/Qwen3-4B-Instruct-2507   (r=96 rsLoRA — +20.3 pts GPQA / +11.6 pts MMLU-Pro!)
"""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_OUT = ROOT / "notebooks" / "train_sri_lanka_v4_both.ipynb"

EMBED_FILES = {
    "/content/v4_staged/sri_lanka_v3_multiaug_cpt.jsonl": ROOT / "data/cpt/sri_lanka_v3_multiaug_cpt.jsonl",
    "/content/v4_staged/sri_lanka_politics_cpt.jsonl": ROOT / "data/cpt/sri_lanka_politics_cpt.jsonl",
    "/content/v4_staged/sri_lanka_sft_master.jsonl": ROOT / "data/sft/sri_lanka_sft_master.jsonl",
    "/content/v4_staged/sri_lanka_sft_val.jsonl": ROOT / "data/sft/sri_lanka_sft_val.jsonl",
    "/content/v4_staged/sri_lanka_dpo.jsonl": ROOT / "data/sft/sri_lanka_dpo.jsonl",
    "/content/v4_staged/sri_lanka_eval_v2.jsonl": ROOT / "data/eval/sri_lanka_eval_v2.jsonl",
    "/content/train_colab_v4.py": ROOT / "scripts/train_colab_v4.py",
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
            "colab": {"provenance": [], "gpuType": "A100"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# 🇱🇰 SRI-LANKA-GPT V4 — Research-Maximized Native 16-Bit Dual Build\n",
                    "\n",
                    "Trains **both** models in **native 16-bit `bfloat16`** (zero NF4 training noise, zero archaic books, **NEFTune OFF**, **de-poisoned RPO**, **Top-2 LoRA soup**, **Monotonic Stage 2 vs Stage 3 safety gate**):\n",
                    "- **`unsloth/Qwen3-1.7B`** (`r=128` rsLoRA)\n",
                    "- **`unsloth/Qwen3-4B-Instruct-2507`** (`r=96` rsLoRA — `+20.3 pts` GPQA, `+11.6 pts` MMLU-Pro over `Qwen3-4B`!)\n",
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
                    "# Cell 2: Unpack embedded V4 datasets + trainer script\n",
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
                    "# Cell 3: Train, Safety-Gate & Export Qwen3-1.7B V4 (16-bit r=128)\n",
                    "!python -u /content/train_colab_v4.py --model 1.7b\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Cell 4: Train, Safety-Gate & Export Qwen3-4B-Instruct-2507 V4 (16-bit r=96)\n",
                    "!python -u /content/train_colab_v4.py --model 4b\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Cell 5: Print full V2 -> V3 -> V4 scoreboard, SHA-256 hashes & download all 4 artifacts\n",
                    "import hashlib, json, pathlib, zipfile\n",
                    "\n",
                    "def sha256(p):\n",
                    "    h = hashlib.sha256()\n",
                    "    with open(p, 'rb') as f:\n",
                    "        for b in iter(lambda: f.read(4*1024*1024), b''):\n",
                    "            h.update(b)\n",
                    "    return h.hexdigest()\n",
                    "\n",
                    "s17 = json.loads(pathlib.Path('/content/eval_summary_qwen3-1.7b_v4.json').read_text(encoding='utf-8'))\n",
                    "s4  = json.loads(pathlib.Path('/content/eval_summary_qwen3-4b_v4.json').read_text(encoding='utf-8'))\n",
                    "combined = {'v4_qwen3_1.7b': s17, 'v4_qwen3_4b_2507': s4}\n",
                    "pathlib.Path('/content/eval_summary_v4_both.json').write_text(json.dumps(combined, indent=2), encoding='utf-8')\n",
                    "\n",
                    "with zipfile.ZipFile('/content/eval_full_v4_both.zip', 'w', compression=zipfile.ZIP_DEFLATED) as zf:\n",
                    "    zf.write('/content/eval_full_qwen3-1.7b_v4.json', arcname='eval_full_qwen3-1.7b_v4.json')\n",
                    "    zf.write('/content/eval_full_qwen3-4b_v4.json', arcname='eval_full_qwen3-4b_v4.json')\n",
                    "\n",
                    "print('=' * 96)\n",
                    "print('SRI-LANKA-GPT V4 DUAL BUILD COMPLETE — 200-QUESTION SCOREBOARD')\n",
                    "print('=' * 96)\n",
                    "print('  V2 Qwen2.5-1.5B      :  99/200 (49.5% strict, 63.7% concept) | spot= 1/20 ( 5.0%)')\n",
                    "print('  V3 Qwen3-1.7B        :  97/200 (48.5% strict, 63.0% concept) | spot= 9/20 (45.0%)')\n",
                    "print('  V3 Qwen3-4B          : 117/200 (58.5% strict, 72.0% concept) | spot=11/20 (55.0%)')\n",
                    "for label, s in [('V4 Qwen3-1.7B', s17), ('V4 Qwen3-4B-2507', s4)]:\n",
                    "    c = s['eval_200']['combined_200']\n",
                    "    a = s['eval_200']['audit']\n",
                    "    print(f\"  {label:<21}: {c['passed']:>3}/200 ({c['strict_pass_pct']:>5.1f}% strict, {c['concept_hit_pct']:>5.1f}% concept) | spot={a['exact_entity_spot_check_hits']:>2}/{a['exact_entity_spot_check_total']} ({a['exact_entity_spot_check_pct']:>5.1f}%) | win={s['winner_stage']} | CJK={a['cjk_drift_count']}\")\n",
                    "\n",
                    "dl_files = [\n",
                    "    '/content/eval_summary_v4_both.json',\n",
                    "    '/content/eval_full_v4_both.zip',\n",
                    "    '/content/lora_qwen3-1.7b_v4.zip',\n",
                    "    '/content/lora_qwen3-4b_v4.zip',\n",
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
    print(f"Built V4 dual Colab notebook -> {NB_OUT} ({mb:.2f} MB)")
    if mb > 18.0:
        raise RuntimeError(f"Notebook exceeded 18 MB limit: {mb:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
