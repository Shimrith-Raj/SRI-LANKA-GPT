#!/usr/bin/env python3
"""
Build the self-contained Colab notebook for SRI-LANKA-GPT V6 (both models):
  notebooks/train_sri_lanka_v6_both.ipynb

Embeds train_colab_v6.py, grading.py, the fact bank, eval v1/v2/v3, dev-80, and every SFT/CPT file
(gzip + base64), like build_colab_v5_notebook.py. The V6 data files come from
scripts/assemble_v6_data.py; the build stops if they are missing unless --allow-missing-v6.

  python scripts/build_colab_v6_notebook.py
  python scripts/build_colab_v6_notebook.py --allow-missing-v6 --out <dir or .ipynb>
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_NAME = "train_sri_lanka_v6_both.ipynb"
NB_OUT = ROOT / "notebooks" / NB_NAME
DATA_DST = "/content/v6_data"

DATA_FILES = [
    "cpt/sri_lanka_corpus.jsonl",
    "cpt/sri_lanka_wiki_expanded.jsonl",
    "cpt/sri_lanka_politics_cpt.jsonl",
    "cpt/sri_lanka_v3_multiaug_cpt.jsonl",
    "cpt/sri_lanka_v6_paraphrase_cpt.jsonl",
    "sft/sri_lanka_sft_master.jsonl",
    "sft/sri_lanka_sft_val.jsonl",
    "sft/sri_lanka_dev_qa.jsonl",
    "sft/sri_lanka_dpo.jsonl",
    "sft/sri_lanka_v6_short_sft.jsonl",
    "sft/sri_lanka_v6_fp_sft.jsonl",
    "eval/sri_lanka_eval.jsonl",
    "eval/sri_lanka_eval_v2.jsonl",
    "eval/sri_lanka_eval_v3.jsonl",
    "facts/fact_bank.jsonl",
]
V6_FILES = {
    "cpt/sri_lanka_v6_paraphrase_cpt.jsonl",
    "sft/sri_lanka_v6_short_sft.jsonl",
    "sft/sri_lanka_v6_fp_sft.jsonl",
}
SCRIPT_FILES = {
    "/content/train_colab_v6.py": ROOT / "scripts/train_colab_v6.py",
    "/content/grading.py": ROOT / "scripts/grading.py",
}

GPU_ADVICE = """\
## Which GPU to pick (Runtime → Change runtime type)

| Model | Stage 1 full fine-tuning | Notes |
| :--- | :--- | :--- |
| **Qwen3-4B** | **A100 80 GB** recommended (fp32 master weights, bs 4 × ga 4). A100 40 GB works with pure bf16 weights (bs 2 × ga 8). | L4 and T4 are too small: the trainer stops with a message. Use `--cpt-mode lora` there. |
| **Qwen3-1.7B** | L4 24 GB (pure bf16, bs 2 × ga 8) or any A100 (fp32 master weights). | T4 has no bfloat16: use `--cpt-mode lora`. |

- One A100 session can run both training cells. On an L4, run only the 1.7B cell and train the 4B in a later A100 session.
- `--cpt-precision auto` (default) keeps fp32 master weights when they fit, because pure bf16 rounds away many updates at a learning rate of 1e-5 to 2e-5.
- Drive space: the merged 16-bit models are about 3.5 GB (1.7B) and 8 GB (4B), saved to `MyDrive/SRI-LANKA-GPT-V6/`.
- Options: `--cpt-mode {full,lora}`, `--grpo/--no-grpo`, `--smoke` (about 40 rows per dataset, a few steps; run this first on a new runtime), `--cpt-dir <dir>` (reuse a saved CPT base).
- The live dashboard cell is optional. If the tunnel fails, training still runs, and `events.jsonl` is still written to Drive.
"""

LIVE_SERVER_CELL = r'''# Cell 5: Live dashboard feed: read-only HTTP server (port 8765) + cloudflared quick tunnel.
# A failure here never stops training: the trainer still writes events.jsonl to Drive.
import hmac, json, os, pathlib, re, secrets, subprocess, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

RUN_ID = os.environ.get("SLGPT_RUN_ID") or time.strftime("v6_%Y%m%d_%H%M%S", time.gmtime())
_drive = pathlib.Path("/content/drive/MyDrive")
if os.environ.get("SLGPT_LIVE_DIR"):
    LIVE_DIR = pathlib.Path(os.environ["SLGPT_LIVE_DIR"])
elif _drive.exists():
    LIVE_DIR = _drive / "SRI-LANKA-GPT-V6" / "live" / RUN_ID
else:
    LIVE_DIR = pathlib.Path("/content/outputs/live") / RUN_ID
LIVE_DIR.mkdir(parents=True, exist_ok=True)
EVENTS = LIVE_DIR / "events.jsonl"
EVENTS.touch()
TOKEN = os.environ.get("SLGPT_LIVE_TOKEN") or secrets.token_urlsafe(18)
os.environ.update(SLGPT_RUN_ID=RUN_ID, SLGPT_LIVE_DIR=str(LIVE_DIR), SLGPT_LIVE_TOKEN=TOKEN)  # inherited by the !python cells
PORT = 8765


class _Feed:
    """Reads complete lines from events.jsonl as it grows."""

    def __init__(self, path):
        self.path, self.offset, self.rows, self.lock = path, 0, [], threading.Lock()

    def refresh(self):
        with self.lock:
            try:
                with open(self.path, "rb") as f:
                    f.seek(self.offset)
                    chunk = f.read()
            except OSError:
                return
            end = chunk.rfind(b"\n")
            if end < 0:
                return
            self.offset += end + 1
            for raw in chunk[: end + 1].splitlines():
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    self.rows.append((int(json.loads(line)["seq"]), line))
                except Exception:
                    pass

    def since(self, seq, limit):
        self.refresh()
        with self.lock:
            return [line for s, line in self.rows if s > seq][:limit]

    def last_seq(self):
        self.refresh()
        with self.lock:
            return self.rows[-1][0] if self.rows else 0


FEED = _Feed(EVENTS)


class _Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)
        token = (q.get("token") or [""])[0]
        if not hmac.compare_digest(token.encode(), TOKEN.encode()):
            return self._send(403, json.dumps({"error": "forbidden"}))
        if url.path == "/health":
            return self._send(200, json.dumps({"ok": True, "run_id": RUN_ID, "last_seq": FEED.last_seq()}))
        if url.path == "/events":
            try:
                since = int((q.get("since") or ["0"])[0])
                limit = max(1, min(5000, int((q.get("limit") or ["5000"])[0])))
            except ValueError:
                return self._send(400, json.dumps({"error": "since and limit must be integers"}))
            lines = FEED.since(since, limit)
            return self._send(200, "\n".join(lines) + ("\n" if lines else ""), "application/x-ndjson")
        return self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        self._send(405, json.dumps({"error": "read-only"}))

    do_PUT = do_DELETE = do_PATCH = do_POST

    def log_message(self, *args):
        pass


def start_server():
    global _SERVER
    try:
        _SERVER.shutdown()  # re-running the cell replaces the old server
        _SERVER.server_close()
    except Exception:
        pass
    _SERVER = ThreadingHTTPServer(("127.0.0.1", PORT), _Handler)
    threading.Thread(target=_SERVER.serve_forever, daemon=True).start()


def start_tunnel(timeout=90):
    binp = pathlib.Path("/content/cloudflared")
    if not binp.exists():
        urllib.request.urlretrieve(
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", binp
        )
        binp.chmod(0o755)
    logp = pathlib.Path("/content/cloudflared.log")
    logf = open(logp, "w")
    proc = subprocess.Popen(
        [str(binp), "tunnel", "--no-autoupdate", "--url", f"http://localhost:{PORT}"],
        stdout=logf, stderr=subprocess.STDOUT,
    )
    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(1)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", logp.read_text(errors="ignore"))
        if m:
            return m.group(0)
        if proc.poll() is not None:
            break
    raise RuntimeError("no trycloudflare URL in /content/cloudflared.log")


try:
    start_server()
    print(f"Live server on http://127.0.0.1:{PORT} | events: {EVENTS}")
except Exception as e:
    print(f"[WARN] live server did not start ({e}); training is not affected.")

DASHBOARD_URL = None
if os.environ.get("SLGPT_NO_TUNNEL") != "1":
    try:
        DASHBOARD_URL = start_tunnel()
    except Exception as e:
        print(f"[WARN] cloudflared tunnel failed ({e}); training is not affected. events.jsonl is still on Drive.")
if DASHBOARD_URL:
    print(f"DASHBOARD URL: {DASHBOARD_URL}  TOKEN: {TOKEN}")
print(f"RUN_ID: {RUN_ID}")
'''

ZIP_CELL = r'''# Cell 8: Scoreboard, zip the eval files, copy to Drive, download the small files
import json, pathlib, shutil, zipfile

C = pathlib.Path("/content")
SFX = "" if (C / "eval_summary_v6_both.json").exists() else "_smoke"  # a smoke run writes *_smoke files
both_p = C / f"eval_summary_v6_both{SFX}.json"
both = json.loads(both_p.read_text(encoding="utf-8")) if both_p.exists() else {}
print("=" * 100)
print("SRI-LANKA-GPT V6 — keyword scores (the headline 'fully correct' score comes from the judge on your PC)")
print("=" * 100)
print("  V5 judged fully correct (baseline): 4B 124/200 (62%), 1.7B 46/200 (23%)")
for key, s in sorted(both.items()):
    w = s["winner"]
    d, v, t = w["dev80"]["combined"], w["v1v2"]["combined"], w["v3"]["combined"]
    print(f"  {key:<11} winner={s['winner_stage']:<12} dev80 {d['passed']:>2}/{d['total']} | v1+v2 {v['passed']:>3}/{v['total']} "
          f"({v['strict_pass_pct']:.1f}%) | v3 {t['passed']:>3}/{t['total']} ({t['strict_pass_pct']:.1f}%) | "
          f"avg words {v['mean_words']} | {s['elapsed_min']:.0f} min")

files = [p for p in [both_p, *sorted(C.glob(f"eval_full_qwen3-*_v6{SFX}.json")), *sorted(C.glob(f"eval_summary_qwen3-*_v6{SFX}.json"))] if p.exists()]
zip_p = C / f"eval_full_v6_both{SFX}.zip"
with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in files:
        zf.write(p, arcname=p.name)
print(f"\nZipped {len(files)} files -> {zip_p} ({zip_p.stat().st_size / 2**20:.1f} MB)")

drive = pathlib.Path("/content/drive/MyDrive/SRI-LANKA-GPT-V6")
if drive.exists():
    shutil.copy2(zip_p, drive / zip_p.name)
    print("Copied to", drive)
    for p in sorted(drive.glob("*.zip")):
        print(f"  {p.name:<44} {p.stat().st_size / 2**30:6.2f} GiB")

from google.colab import files as colab_files
for p in (both_p, zip_p):
    if p.exists():
        colab_files.download(str(p))
'''


def b64_gzip(path: Path) -> str:
    return base64.b64encode(gzip.compress(path.read_bytes(), compresslevel=9)).decode("ascii")


def code_cell(src: str) -> dict:
    lines = src.splitlines(keepends=True)
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}


def md_cell(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow-missing-v6", action="store_true", help="build without the V6 data files (testing only)")
    ap.add_argument("--out", type=Path, default=NB_OUT, help="output .ipynb path, or a directory")
    ap.add_argument("--smoke", action="store_true",
                    help="build a smoke-test notebook (train cells pass --smoke) as train_sri_lanka_v6_smoke.ipynb")
    args = ap.parse_args()
    name = NB_NAME.replace(".ipynb", "_smoke.ipynb") if args.smoke else NB_NAME
    out = args.out / name if (args.out.suffix != ".ipynb") else args.out
    if args.smoke and args.out == NB_OUT:
        out = NB_OUT.with_name(name)

    missing_v6 = [rel for rel in DATA_FILES if rel in V6_FILES and not (ROOT / "data" / rel).exists()]
    if missing_v6 and not args.allow_missing_v6:
        print(
            "V6 data files are missing:\n  " + "\n  ".join(f"data/{m}" for m in missing_v6)
            + "\nRun scripts/assemble_v6_data.py first (or pass --allow-missing-v6 for a test build).",
            file=sys.stderr,
        )
        return 2

    embed = {}
    for rel in DATA_FILES:
        src = ROOT / "data" / rel
        if rel in missing_v6:
            print(f"[WARN] not embedding missing V6 file data/{rel}")
            continue
        if not src.exists():
            raise FileNotFoundError(f"Missing file to embed: {src}")
        embed[f"{DATA_DST}/{rel}"] = b64_gzip(src)
    for dst, src in SCRIPT_FILES.items():
        if not src.exists():
            raise FileNotFoundError(f"Missing file to embed: {src}")
        embed[dst] = b64_gzip(src)

    embed_block = "EMBEDDED = {\n" + "".join(f"    {k!r}: {v!r},\n" for k, v in embed.items()) + "}\n"
    unpack_src = (
        "# Cell 3: Unpack the embedded V6 data, grading.py and the trainer\n"
        "import base64, gzip, pathlib\n\n"
        + embed_block
        + "\nfor dst, b64 in EMBEDDED.items():\n"
        "    p = pathlib.Path(dst)\n"
        "    p.parent.mkdir(parents=True, exist_ok=True)\n"
        "    p.write_bytes(gzip.decompress(base64.b64decode(b64)))\n"
        "    print(f\"Wrote {dst} ({p.stat().st_size:,} bytes)\")\n"
        + (f"print({'WARNING: built with --allow-missing-v6, missing ' + ', '.join(missing_v6) + '. For test runs only.'!r})\n" if missing_v6 else "")
    )
    train_flags = (" --allow-missing-v6" if missing_v6 else "") + (" --smoke" if args.smoke else "")

    title = (
        "# SRI-LANKA-GPT V6: full fine-tuning CPT → short-answer SFT → RPO with hard negatives → GRPO\n\n"
        "Trains `unsloth/Qwen3-1.7B` and `unsloth/Qwen3-4B-Instruct-2507`, closed book (no retrieval).\n"
        "Stage 1 fully fine-tunes on the V6 paraphrase corpus plus the V5 CPT mix. Stages 2-4 add a LoRA (r=64, rsLoRA scale 2.0) "
        "on top of the saved CPT model. Dev-80 picks the winning stage; eval v3 is scored once, on the winner.\n\n"
        "Run the cells in order. The dashboard cell prints `DASHBOARD URL: ... TOKEN: ...` for the dashboard on your PC.\n"
    )

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "A100", "machine_shape": "hm"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [
            md_cell(title),
            md_cell(GPU_ADVICE),
            code_cell(
                "# Cell 1: GPU check\n"
                "!nvidia-smi\n"
                "import subprocess\n"
                "out = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip()\n"
                "name, mem_mib = [x.strip() for x in out.split(',')[:2]] if out else ('none', '0')\n"
                "gib = float(mem_mib) / 1024\n"
                "print(f'GPU: {name} ({gib:.1f} GiB)')\n"
                "if gib >= 75: print('OK: both models, fp32 master weights for full-FT CPT.')\n"
                "elif gib >= 38: print('OK: both models. 4B full-FT runs in pure bf16 (an 80 GB A100 is better).')\n"
                "elif gib >= 21: print('1.7B only (full FT). The 4B needs an A100, or --cpt-mode lora.')\n"
                "else: print('Too small for full-FT CPT. Switch to an A100/L4 runtime, or add --cpt-mode lora to the train cells.')\n"
            ),
            code_cell(
                "# Cell 2: Install Unsloth (same as V5)\n"
                "!pip install -q --upgrade unsloth unsloth_zoo\n"
                "!pip install -q --force-reinstall \"protobuf==3.20.3\"\n"
                "!pip uninstall -y -q wandb\n"
                "!pip list 2>/dev/null | grep -i -E '^(unsloth|unsloth.zoo|trl|transformers|peft|torch|bitsandbytes) '\n"
            ),
            code_cell(unpack_src),
            code_cell(
                "# Cell 4: Mount Google Drive (live events, summaries and merged models are saved to MyDrive/SRI-LANKA-GPT-V6)\n"
                "from google.colab import drive\n"
                "drive.mount('/content/drive')\n"
                "import pathlib\n"
                "pathlib.Path('/content/drive/MyDrive/SRI-LANKA-GPT-V6').mkdir(parents=True, exist_ok=True)\n"
            ),
            code_cell(LIVE_SERVER_CELL),
            code_cell(
                "# Cell 6: Train Qwen3-1.7B (Stage 1 full-FT CPT in a child process, then LoRA SFT / RPO / GRPO)\n"
                "# Options: --cpt-mode lora | --no-grpo | --smoke | --cpt-dir /content/cpt_base_v6_1.7b\n"
                f"!UNSLOTH_BLOCK_CUDAGRAPHS=0 UNSLOTH_GC_KEEP_LAYERS=0 python -u /content/train_colab_v6.py --model 1.7b --cpt-mode full{train_flags}\n"
            ),
            code_cell(
                "# Cell 7: Train Qwen3-4B-Instruct-2507 (needs an A100 for full-FT CPT)\n"
                "# Options: --cpt-mode lora | --no-grpo | --smoke | --cpt-dir /content/cpt_base_v6_4b\n"
                f"!UNSLOTH_BLOCK_CUDAGRAPHS=0 UNSLOTH_GC_KEEP_LAYERS=0 python -u /content/train_colab_v6.py --model 4b --cpt-mode full{train_flags}\n"
            ),
            code_cell(ZIP_CELL),
        ],
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    mb = out.stat().st_size / (1024 * 1024)
    print(f"Built V6 notebook -> {out} ({mb:.2f} MB, {len(embed)} embedded files)")
    if mb > 25.0:
        print(f"[WARN] {mb:.1f} MB is large for Colab; consider loading the paraphrase CPT file from Drive instead.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
