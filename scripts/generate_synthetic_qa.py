#!/usr/bin/env python3
"""
Expand the Sri Lanka SFT dataset using grounded synthetic Q&A generation.

Reads chunks from data/cpt/sri_lanka_corpus.jsonl and calls either:
  - Gemini API (set GEMINI_API_KEY, optional GEMINI_MODEL)
  - Any OpenAI-compatible API: OpenAI, OpenRouter, Groq, or local Ollama
    (set OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL)

Generates 3-5 strictly grounded Q&A pairs per chunk, deduplicates against
data/sft/sri_lanka_seed_sft.jsonl and data/eval/sri_lanka_eval.jsonl,
supports resume-from-checkpoint, and writes data/sft/sri_lanka_sft_full.jsonl.

Example usage (Ollama local):
    set OPENAI_BASE_URL=http://localhost:11434/v1
    set OPENAI_API_KEY=ollama
    set OPENAI_MODEL=qwen2.5:3b
    python scripts/generate_synthetic_qa.py --max-chunks 50

Example usage (Gemini):
    set GEMINI_API_KEY=your_key_here
    python scripts/generate_synthetic_qa.py --provider gemini --max-chunks 200
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Set

import requests

SYSTEM_PROMPT = (
    "You are SRI-LANKA-GPT, a knowledgeable, accurate, and friendly expert on "
    "Sri Lanka — covering its history, geography, cuisine, culture, festivals, "
    "religions, UNESCO landmarks, wildlife, languages, society, economy, and "
    "governance. Answer clearly and directly from your knowledge without tool "
    "calling. When asked non-Sri-Lanka questions, answer helpfully and normally."
)

GENERATION_INSTRUCTION = """You are creating high-quality supervised fine-tuning (SFT) Q&A pairs strictly grounded in the provided passage about Sri Lanka.

Rules:
1. Generate {n} diverse question-and-answer pairs covering facts DIRECTLY supported by the passage.
2. Mix question styles: factual, "why/how", chronological/historical, and accessible explanation.
3. Each answer must be accurate, self-contained, natural, and 2-5 sentences long (do NOT say "according to the passage" or "the text states").
4. Do NOT invent facts outside the passage.
5. Return ONLY a valid JSON array of objects: [{{"question": "...", "answer": "..."}}]. No markdown fences or extra text.

Topic: {title} ({section})
Pillar: {pillar}

Passage:
{text}
"""


def normalize_prompt(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_json_array(raw: str) -> List[dict]:
    cleaned = raw.strip()
    # Strip optional markdown code fences
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    data = json.loads(cleaned[start : end + 1])
    if not isinstance(data, list):
        return []
    out = []
    for item in data:
        if isinstance(item, dict) and item.get("question") and item.get("answer"):
            out.append(
                {
                    "question": str(item["question"]).strip(),
                    "answer": str(item["answer"]).strip(),
                }
            )
    return out


def call_openai_compatible(prompt: str, base_url: str, api_key: str, model: str) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.4,
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=90)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def call_gemini(prompt: str, api_key: str, model: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    params = {"key": api_key}
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4, "responseMimeType": "application/json"},
    }
    resp = requests.post(url, params=params, json=payload, timeout=90)
    resp.raise_for_status()
    return resp.json()["candidates"][0]["content"]["parts"][0]["text"]


def load_corpus_sources(corpus_arg: str) -> List[dict]:
    """Load JSONL rows from a file path, directory (all *.jsonl), or glob pattern."""
    path = Path(corpus_arg)
    if path.is_dir():
        files = sorted(path.glob("*.jsonl"))
    elif path.is_file():
        files = [path]
    else:
        files = [Path(p) for p in sorted(glob.glob(corpus_arg))]
    rows: List[dict] = []
    for fp in files:
        rows.extend(load_jsonl(fp))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate grounded synthetic Sri Lanka SFT Q&A.")
    parser.add_argument(
        "--corpus",
        type=str,
        default="data/cpt",
        help="CPT JSONL file, directory (all *.jsonl), or glob pattern (default: data/cpt).",
    )
    parser.add_argument("--seed", type=Path, default=Path("data/sft/sri_lanka_seed_sft.jsonl"))
    parser.add_argument("--eval", type=Path, default=Path("data/eval/sri_lanka_eval.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/sft/sri_lanka_sft_full.jsonl"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/synthetic_qa_done_ids.json"),
        help="Checkpoint file storing processed corpus chunk IDs.",
    )
    parser.add_argument(
        "--provider",
        choices=["auto", "openai", "gemini"],
        default="auto",
        help="API provider (default: auto-detect from env vars).",
    )
    parser.add_argument("--pairs-per-chunk", type=int, default=4)
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--delay", type=float, default=0.5)
    args = parser.parse_args()

    provider = args.provider
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    openai_base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
    openai_model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip()
    gemini_model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash").strip()

    if provider == "auto":
        if gemini_key:
            provider = "gemini"
        elif openai_key:
            provider = "openai"
        else:
            print(
                "No API key found. Set GEMINI_API_KEY or OPENAI_API_KEY "
                "(and optionally OPENAI_BASE_URL / OPENAI_MODEL for OpenRouter, Groq, or Ollama).",
                file=sys.stderr,
            )
            return 1

    corpus = load_corpus_sources(args.corpus)
    if not corpus:
        print(f"Empty or missing corpus: {args.corpus}", file=sys.stderr)
        return 1

    seed_rows = load_jsonl(args.seed)
    eval_rows = load_jsonl(args.eval)

    # Load previously generated output if resuming
    existing_out = load_jsonl(args.output)
    done_ids: Set[str] = set()
    if args.checkpoint.exists():
        done_ids = set(json.loads(args.checkpoint.read_text(encoding="utf-8")))

    blocked_prompts: Set[str] = set()
    for row in seed_rows + existing_out:
        first_user = next(
            (m.get("content", "") for m in row.get("messages", []) if m.get("role") == "user"), ""
        )
        if first_user:
            blocked_prompts.add(normalize_prompt(first_user))
    for row in eval_rows:
        q = row.get("question", "")
        if q:
            blocked_prompts.add(normalize_prompt(q))

    # Start output file with seed rows if creating fresh
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    if not args.output.exists():
        with args.output.open("w", encoding="utf-8") as f:
            for row in seed_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    pending = [c for c in corpus if c["id"] not in done_ids]
    if args.max_chunks is not None:
        pending = pending[: args.max_chunks]

    print(
        f"Provider: {provider} | Pending chunks: {len(pending)} "
        f"(already done: {len(done_ids)}) | Pairs/chunk: {args.pairs_per_chunk}"
    )

    added_total = 0
    for idx, chunk in enumerate(pending, start=1):
        prompt = GENERATION_INSTRUCTION.format(
            n=args.pairs_per_chunk,
            title=chunk.get("title", ""),
            section=chunk.get("section", ""),
            pillar=chunk.get("pillar", ""),
            text=chunk.get("text", ""),
        )
        try:
            if provider == "gemini":
                raw = call_gemini(prompt, gemini_key, gemini_model)
            else:
                raw = call_openai_compatible(prompt, openai_base, openai_key, openai_model)
            pairs = extract_json_array(raw)
        except Exception as exc:
            print(f"[{idx}/{len(pending)}] [WARN] {chunk['id']} failed: {exc}", file=sys.stderr)
            time.sleep(args.delay * 2)
            continue

        new_records: List[Dict] = []
        for p_idx, pair in enumerate(pairs, start=1):
            norm_q = normalize_prompt(pair["question"])
            if not norm_q or norm_q in blocked_prompts:
                continue
            if len(pair["answer"].split()) < 10:
                continue
            blocked_prompts.add(norm_q)
            new_records.append(
                {
                    "id": f"synth__{chunk['id']}__{p_idx:02d}",
                    "pillar": chunk["pillar"],
                    "source_id": chunk["id"],
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": pair["question"]},
                        {"role": "assistant", "content": pair["answer"]},
                    ],
                }
            )

        if new_records:
            with args.output.open("a", encoding="utf-8") as f:
                for rec in new_records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            added_total += len(new_records)

        done_ids.add(chunk["id"])
        args.checkpoint.write_text(json.dumps(sorted(done_ids), indent=2), encoding="utf-8")

        if idx % 10 == 0 or idx == len(pending):
            print(f"[{idx}/{len(pending)}] Added {added_total} new grounded Q&A pairs so far.")
        time.sleep(args.delay)

    print(f"Done! Added {added_total} synthetic Q&A pairs -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
