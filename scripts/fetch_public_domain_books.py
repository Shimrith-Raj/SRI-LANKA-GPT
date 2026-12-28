#!/usr/bin/env python3
"""
Download and clean public-domain historical books about Sri Lanka (Ceylon)
from Project Gutenberg for Stage 1 Continued Pretraining (CPT).

Books included:
  - 14346: An Historical Relation of the Island Ceylon in the East Indies (Robert Knox, 1681)
  - 13552: Ceylon: An Account of the Island Physical, Historical, and Topographical (Sir James Emerson Tennent)
  - 13325: Sketches of the Natural History of Ceylon (Sir James Emerson Tennent)
  - 57399: Village Folk-Tales of Ceylon, Vol. 2 (Henry Parker)
  -  2036: Eight Years' Wanderings in Ceylon (Sir Samuel White Baker)

Output:
  data/cpt/sri_lanka_books.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import requests

USER_AGENT = (
    "SRI-LANKA-GPT-DatasetBuilder/1.0 "
    "(https://github.com/Shimrith-Raj/SRI-LANKA-GPT)"
)

BOOKS: List[Dict[str, object]] = [
    {
        "id": 14346,
        "slug": "robert_knox_historical_relation_ceylon",
        "title": "An Historical Relation of the Island Ceylon in the East Indies",
        "author": "Robert Knox",
        "pillar": "ancient_medieval_history",
    },
    {
        "id": 13552,
        "slug": "emerson_tennent_ceylon_account",
        "title": "Ceylon: An Account of the Island Physical, Historical, and Topographical",
        "author": "Sir James Emerson Tennent",
        "pillar": "colonial_modern_history",
    },
    {
        "id": 13325,
        "slug": "emerson_tennent_natural_history_ceylon",
        "title": "Sketches of the Natural History of Ceylon",
        "author": "Sir James Emerson Tennent",
        "pillar": "wildlife_biodiversity",
    },
    {
        "id": 57399,
        "slug": "henry_parker_village_folktales_ceylon_v2",
        "title": "Village Folk-Tales of Ceylon, Vol. 2",
        "author": "Henry Parker",
        "pillar": "culture_arts_festivals",
    },
    {
        "id": 2036,
        "slug": "samuel_baker_eight_years_wanderings_ceylon",
        "title": "Eight Years' Wanderings in Ceylon",
        "author": "Sir Samuel White Baker",
        "pillar": "geography_climate",
    },
]

PG_START_RE = re.compile(
    r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
    re.IGNORECASE,
)
PG_END_RE = re.compile(
    r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
    re.IGNORECASE,
)
ILLUSTRATION_RE = re.compile(r"\[Illustration[^\]]*\]", re.IGNORECASE)
FOOTNOTE_MARKER_RE = re.compile(r"\[\d+\]")
DOT_LEADER_RE = re.compile(r"\.{4,}|\s{4,}\d+\s*$")


def download_book(session: requests.Session, ebook_id: int) -> Optional[str]:
    urls = [
        f"https://www.gutenberg.org/cache/epub/{ebook_id}/pg{ebook_id}.txt",
        f"https://www.gutenberg.org/files/{ebook_id}/{ebook_id}-0.txt",
        f"https://www.gutenberg.org/files/{ebook_id}/{ebook_id}.txt",
    ]
    for url in urls:
        try:
            resp = session.get(url, timeout=60)
            if resp.status_code == 200 and len(resp.text) > 5000:
                resp.encoding = "utf-8"
                text = resp.text
                # Fallback if replacement chars are excessive
                if text.count("\ufffd") > 50:
                    text = resp.content.decode("latin-1", errors="replace")
                return text
        except requests.RequestException as exc:
            print(f"  [WARN] Error fetching {url}: {exc}", file=sys.stderr)
    return None


def strip_gutenberg_boilerplate(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    start_match = PG_START_RE.search(text)
    if start_match:
        text = text[start_match.end() :]
    end_match = PG_END_RE.search(text)
    if end_match:
        text = text[: end_match.start()]
    return text.strip()


def clean_paragraphs(raw_text: str) -> List[str]:
    """Unwrap hard line-wraps inside paragraphs while skipping TOC/illustration/noise."""
    raw_text = ILLUSTRATION_RE.sub("", raw_text)
    raw_text = FOOTNOTE_MARKER_RE.sub("", raw_text)

    blocks = re.split(r"\n\s*\n+", raw_text)
    paragraphs: List[str] = []

    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        # Skip blocks that look like tables of contents with dot leaders or page numbers
        leader_lines = sum(1 for ln in lines if DOT_LEADER_RE.search(ln))
        if leader_lines >= 2:
            continue
        # Skip very short frontmatter / divider / page-number blocks
        joined = " ".join(lines)
        joined = re.sub(r"\s+", " ", joined).strip()
        # Drop pure punctuation/underscore dividers
        if not re.search(r"[A-Za-z]{3,}", joined):
            continue
        # Skip overly noisy uppercase-only table/index fragments
        alpha = [c for c in joined if c.isalpha()]
        if len(alpha) > 30 and sum(1 for c in alpha if c.isupper()) / len(alpha) > 0.75:
            continue
        paragraphs.append(joined)

    # Trim obvious early frontmatter (e.g., transcriber note, printer colophon)
    # Keep paragraphs starting once prose begins (first paragraph >= 35 words within first 40 blocks)
    start_idx = 0
    for i, p in enumerate(paragraphs[:40]):
        pl = p.lower()
        if any(
            skip in pl
            for skip in (
                "transcriber's note",
                "transcribers note",
                "produced by",
                "project gutenberg",
                "table of contents",
                "list of illustrations",
            )
        ):
            start_idx = i + 1
            continue
        if len(p.split()) >= 35:
            start_idx = i
            break

    return paragraphs[start_idx:]


def chunk_book(
    paragraphs: List[str],
    title: str,
    author: str,
    target_min: int = 450,
    target_max: int = 850,
) -> List[str]:
    chunks: List[str] = []
    buf: List[str] = []
    words = 0

    for para in paragraphs:
        pw = len(para.split())
        if pw > target_max:
            if buf:
                chunks.append("\n\n".join(buf))
                buf = []
                words = 0
            sents = re.split(r"(?<=[.!?])\s+", para)
            s_buf: List[str] = []
            s_words = 0
            for s in sents:
                sw = len(s.split())
                if s_buf and s_words + sw > target_max:
                    chunks.append(" ".join(s_buf))
                    s_buf = [s]
                    s_words = sw
                else:
                    s_buf.append(s)
                    s_words += sw
            if s_buf:
                chunks.append(" ".join(s_buf))
            continue

        if buf and words + pw > target_max:
            chunks.append("\n\n".join(buf))
            buf = [para]
            words = pw
        else:
            buf.append(para)
            words += pw

        if words >= (target_min + target_max) // 2:
            chunks.append("\n\n".join(buf))
            buf = []
            words = 0

    if buf:
        tail = "\n\n".join(buf)
        if chunks and words < 120 and len(chunks[-1].split()) + words <= target_max + 200:
            chunks[-1] = chunks[-1] + "\n\n" + tail
        else:
            chunks.append(tail)

    formatted: List[str] = []
    for idx, body in enumerate(chunks, start=1):
        if len(body.split()) < 80:
            continue
        header = f"# {title} by {author} (Excerpt {idx})"
        formatted.append(f"{header}\n\n{body}")
    return formatted


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download public-domain Sri Lanka books from Project Gutenberg into CPT JSONL."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/cpt/sri_lanka_books.jsonl"),
    )
    args = parser.parse_args()

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    all_records: List[dict] = []
    book_stats: List[str] = []

    for book in BOOKS:
        ebook_id = int(book["id"])
        title = str(book["title"])
        author = str(book["author"])
        pillar = str(book["pillar"])
        slug = str(book["slug"])
        url = f"https://www.gutenberg.org/ebooks/{ebook_id}"

        print(f"Downloading [{ebook_id}] {title} ({author})...")
        raw = download_book(session, ebook_id)
        if not raw:
            print(f"  [WARN] Could not download eBook #{ebook_id}; skipping.", file=sys.stderr)
            continue

        stripped = strip_gutenberg_boilerplate(raw)
        paragraphs = clean_paragraphs(stripped)
        chunks = chunk_book(paragraphs, title=title, author=author)

        book_words = 0
        for idx, text in enumerate(chunks, start=1):
            wc = len(text.split())
            book_words += wc
            all_records.append(
                {
                    "id": f"book__{slug}__{idx:04d}",
                    "pillar": pillar,
                    "title": f"{title} ({author})",
                    "section": f"Excerpt {idx}",
                    "text": text,
                    "word_count": wc,
                    "url": url,
                    "license": "Public Domain",
                }
            )

        msg = f"  -> {len(chunks):>4} excerpts | {book_words:>8,} words"
        print(msg)
        book_stats.append(f"{title}: {len(chunks)} excerpts ({book_words:,} words)")
        time.sleep(0.5)

    with args.output.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total_words = sum(r["word_count"] for r in all_records)
    size_mb = args.output.stat().st_size / (1024 * 1024) if args.output.exists() else 0.0
    print(f"\nSaved {len(all_records)} book excerpts ({total_words:,} words, {size_mb:.2f} MB) -> {args.output}")
    return 0 if all_records else 1


if __name__ == "__main__":
    raise SystemExit(main())
