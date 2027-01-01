#!/usr/bin/env python3
"""Generate the self-contained Colab notebook notebooks/datagen_v6.ipynb (fact bank + script embedded)."""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_OUT = ROOT / "notebooks" / "datagen_v6.ipynb"

EMBED_FILES = {
    "/content/v6_staged/fact_bank.jsonl": ROOT / "data/facts/fact_bank.jsonl",
    "/content/colab_datagen_v6.py": ROOT / "scripts/colab_datagen_v6.py",
}

INTRO = """\
# SRI-LANKA-GPT V6: training data generation

Teacher model: `Qwen/Qwen3-30B-A3B-Instruct-2507` (Apache 2.0) through vLLM.

**GPU (Runtime > Change runtime type):**
- **A100 80 GB (preferred)**, or a larger card such as H100 / G4. Roughly 1 to 2 hours. Either model repo fits.
- **A100 40 GB**: use the default FP8 repo. Memory is tight and A100 runs FP8 weights with 16-bit activations, so expect roughly 3 to 5 hours.
- T4 and L4 are too small.

These times are estimates (about 4.5M generated tokens) and have not been measured.

Progress is saved to `MyDrive/SRI-LANKA-GPT-V6/out` after every batch. If Colab disconnects, run all cells again and it resumes.
"""


def code(*lines: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": "\n".join(lines).splitlines(keepends=True),
    }


def b64_gzip(path: Path) -> str:
    return base64.b64encode(gzip.compress(path.read_bytes(), compresslevel=9, mtime=0)).decode("ascii")


def main() -> int:
    embedded = ["EMBEDDED = {"]
    for dst, src in EMBED_FILES.items():
        if not src.exists():
            raise FileNotFoundError(f"Missing file to embed: {src}")
        embedded.append(f"    {dst!r}: {b64_gzip(src)!r},")
    embedded.append("}")

    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": INTRO.splitlines(keepends=True)},
        code("# Cell 1: check the GPU and install vLLM", "!nvidia-smi", "!pip install -q vllm"),
        code(
            "# Cell 2: unpack the embedded fact bank and datagen script",
            "import base64, gzip, pathlib",
            *embedded,
            "for dst, b64 in EMBEDDED.items():",
            "    p = pathlib.Path(dst)",
            "    p.parent.mkdir(parents=True, exist_ok=True)",
            "    p.write_bytes(gzip.decompress(base64.b64decode(b64)))",
            "    print(f'Wrote {dst} ({p.stat().st_size:,} bytes)')",
        ),
        code(
            "# Cell 3: mount Drive so a disconnect can resume",
            "from google.colab import drive",
            "drive.mount('/content/drive')",
            "import pathlib",
            "pathlib.Path('/content/drive/MyDrive/SRI-LANKA-GPT-V6/out').mkdir(parents=True, exist_ok=True)",
        ),
        code(
            "# Cell 4: run all stages (safe to re-run; finished ids are skipped)",
            "import torch",
            "gb = torch.cuda.get_device_properties(0).total_memory / 1e9",
            "MODEL = 'Qwen/Qwen3-30B-A3B-Instruct-2507-FP8'",
            "# On 80 GB or more you may use the bf16 repo instead:",
            "# MODEL = 'Qwen/Qwen3-30B-A3B-Instruct-2507'",
            "print(f'GPU memory: {gb:.0f} GB | model: {MODEL}')",
            "# V6.1: regenerate only the rewrites and false-premise items with the stricter prompts.",
            "# The old files are kept as *.old.jsonl. Set REDO_V61 = False for a full first run.",
            "REDO_V61 = True",
            "EXTRA = '--stages rewrite false_premise verify --redo rewrite false_premise' if REDO_V61 else ''",
            "!python -u /content/colab_datagen_v6.py --facts /content/v6_staged/fact_bank.jsonl "
            "--out /content/drive/MyDrive/SRI-LANKA-GPT-V6/out --model {MODEL} {EXTRA}",
        ),
        code(
            "# Cell 5: zip the outputs to Drive",
            "import shutil",
            "base = '/content/drive/MyDrive/SRI-LANKA-GPT-V6'",
            "shutil.make_archive(base + '/datagen_v6_out', 'zip', base + '/out')",
            "print(base + '/datagen_v6_out.zip')",
        ),
    ]
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "A100"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [{"id": f"cell{i}", **c} for i, c in enumerate(cells)],
    }
    NB_OUT.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Built {NB_OUT} ({NB_OUT.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
