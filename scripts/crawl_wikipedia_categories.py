#!/usr/bin/env python3
"""
Crawl comprehensive English Wikipedia categories about Sri Lanka to expand
the Continued Pretraining (CPT) corpus so the model covers how Sri Lanka
became, how it runs, its history, districts, towns, governance, laws,
railways, universities, temples, wildlife, culture, and economy.

Deduplicates against data/cpt/sri_lanka_corpus.jsonl, filters out boilerplate/
index/template/stub pages, balances articles across all 10 pillars, and writes:
    data/cpt/sri_lanka_wiki_expanded.jsonl
(Auto-shards into *_part1.jsonl, *_part2.jsonl if size exceeds --shard-mb.)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set, Tuple
from urllib.parse import quote

import requests

# Reuse cleaning/chunking utilities from fetch_wikipedia_corpus.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_wikipedia_corpus import (  # noqa: E402
    API_URL,
    USER_AGENT,
    chunk_section,
    split_sections,
    wiki_url,
)

PILLAR_CATEGORIES: Dict[str, List[str]] = {
    "ancient_medieval_history": [
        "Category:History of Sri Lanka",
        "Category:Ancient Sri Lanka",
        "Category:Sri Lankan monarchs",
        "Category:Kingdoms of Sri Lanka",
        "Category:Anuradhapura Kingdom",
        "Category:Polonnaruwa Kingdom",
        "Category:Kingdom of Kandy",
    ],
    "colonial_modern_history": [
        "Category:Colonial Sri Lanka",
        "Category:British Ceylon",
        "Category:Dutch Ceylon",
        "Category:Portuguese Ceylon",
        "Category:Sri Lankan Civil War",
        "Category:Prime Ministers of Sri Lanka",
        "Category:Presidents of Sri Lanka",
    ],
    "geography_climate": [
        "Category:Geography of Sri Lanka",
        "Category:Districts of Sri Lanka",
        "Category:Provinces of Sri Lanka",
        "Category:Cities in Sri Lanka",
        "Category:Rivers of Sri Lanka",
        "Category:Mountains of Sri Lanka",
        "Category:Waterfalls of Sri Lanka",
    ],
    "cuisine_food": [
        "Category:Sri Lankan cuisine",
        "Category:Tea in Sri Lanka",
        "Category:Agriculture in Sri Lanka",
        "Category:Spices",
    ],
    "culture_arts_festivals": [
        "Category:Culture of Sri Lanka",
        "Category:Festivals in Sri Lanka",
        "Category:Sri Lankan music",
        "Category:Sri Lankan literature",
        "Category:Cinema of Sri Lanka",
        "Category:Architecture of Sri Lanka",
    ],
    "religions_philosophy": [
        "Category:Religion in Sri Lanka",
        "Category:Buddhism in Sri Lanka",
        "Category:Buddhist temples in Sri Lanka",
        "Category:Hindu temples in Sri Lanka",
    ],
    "unesco_landmarks": [
        "Category:World Heritage Sites in Sri Lanka",
        "Category:Archaeological sites in Sri Lanka",
        "Category:Forts in Sri Lanka",
    ],
    "wildlife_biodiversity": [
        "Category:National parks of Sri Lanka",
        "Category:Fauna of Sri Lanka",
        "Category:Endemic birds of Sri Lanka",
        "Category:Flora of Sri Lanka",
    ],
    "people_languages_society": [
        "Category:Languages of Sri Lanka",
        "Category:Ethnic groups in Sri Lanka",
        "Category:Education in Sri Lanka",
        "Category:Universities in Sri Lanka",
        "Category:Cricket in Sri Lanka",
        "Category:Health in Sri Lanka",
    ],
    "economy_governance_symbols": [
        "Category:Economy of Sri Lanka",
        "Category:Government of Sri Lanka",
        "Category:Law of Sri Lanka",
        "Category:Ministries of Sri Lanka",
        "Category:Transport in Sri Lanka",
        "Category:Rail transport in Sri Lanka",
        "Category:Banking in Sri Lanka",
        "Category:Military of Sri Lanka",
        "Category:National symbols of Sri Lanka",
    ],
}

SKIP_PREFIXES = (
    "index of ",
    "template:",
    "category:",
    "wikipedia:",
    "portal:",
    "outline of ",
    "bibliography of ",
    "timeline of ",
    "file:",
    "help:",
)

_thread_local = threading.local()


def get_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        s = requests.Session()
        s.headers.update({"User-Agent": USER_AGENT})
        _thread_local.session = s
    return _thread_local.session


def api_get(params: dict, max_retries: int = 4) -> dict:
    session = get_session()
    delay = 0.8
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(API_URL, params=params, timeout=30)
            if resp.status_code in (429, 500, 502, 503, 504):
                if attempt == max_retries:
                    resp.raise_for_status()
                time.sleep(delay)
                delay *= 2
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException:
            if attempt == max_retries:
                raise
            time.sleep(delay)
            delay *= 2
    return {}


def list_category_pages(category: str, limit: int = 100) -> List[str]:
    params = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": category,
        "cmtype": "page",
        "cmlimit": limit,
        "format": "json",
        "formatversion": 2,
    }
    try:
        data = api_get(params)
    except requests.RequestException as exc:
        print(f"  [WARN] Failed listing {category}: {exc}", file=sys.stderr)
        return []
    members = data.get("query", {}).get("categorymembers", [])
    return [m["title"] for m in members if m.get("title")]


def should_keep_title(title: str, category: str) -> bool:
    tl = title.lower().strip()
    if any(tl.startswith(pref) for pref in SKIP_PREFIXES):
        return False
    if "(disambiguation)" in tl:
        return False
    # For the broad "Category:Spices", keep only Sri Lanka-relevant or iconic culinary spices
    if category == "Category:Spices":
        keywords = (
            "cinnamon", "cardamom", "clove", "pepper", "nutmeg", "mace",
            "turmeric", "ginger", "garcinia", "goraka", "lemongrass",
            "pandan", "curry tree", "tamarind", "chili", "cumin", "coriander",
            "fenugreek", "fennel", "mustard", "vanilla", "sri lanka", "ceylon",
        )
        if not any(kw in tl for kw in keywords):
            return False
    # Keep "List of..." sparingly (skip overly narrow list spam)
    if tl.startswith("list of ") and not any(
        keep in tl for keep in ("district", "province", "monarch", "king", "river", "mountain", "national park", "prime minister", "president", "university", "world heritage", "waterfall")
    ):
        return False
    return True


def fetch_article_extract(title: str) -> Tuple[str, str]:
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,
        "exlimit": 1,
        "redirects": 1,
        "format": "json",
        "formatversion": 2,
        "titles": title,
    }
    data = api_get(params)
    pages = data.get("query", {}).get("pages", [])
    for page in pages:
        if not page.get("missing") and page.get("extract"):
            return page["title"], page["extract"]
    return title, ""


def load_existing_titles(core_path: Path) -> Set[str]:
    titles: Set[str] = set()
    if not core_path.exists():
        return titles
    with core_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("title"):
                    titles.add(str(obj["title"]).strip().lower())
            except json.JSONDecodeError:
                continue
    return titles


def process_one(pillar: str, title: str) -> Tuple[str, str, List[dict]]:
    time.sleep(0.08)
    try:
        resolved_title, extract = fetch_article_extract(title)
    except requests.RequestException as exc:
        print(f"  [WARN] Fetch failed for '{title}': {exc}", file=sys.stderr)
        return pillar, title, []

    if not extract or len(extract.split()) < 80:
        return pillar, resolved_title, []

    sections = split_sections(extract)
    article_chunks: List[Tuple[str, str]] = []
    for sec_name, sec_body in sections:
        article_chunks.extend(chunk_section(resolved_title, sec_name, sec_body))

    if not article_chunks and sections:
        merged = "\n\n".join(f"## {s}\n{b}" for s, b in sections)
        if len(merged.split()) >= 60:
            article_chunks.append(("Overview", f"# {resolved_title}\n\n{merged}"))

    url = wiki_url(resolved_title)
    slug = re.sub(r"[^a-z0-9]+", "_", resolved_title.lower()).strip("_")
    records: List[dict] = []
    for c_idx, (sec_name, chunk_text) in enumerate(article_chunks, start=1):
        wc = len(chunk_text.split())
        records.append(
            {
                "id": f"exp__{pillar}__{slug}__{c_idx:03d}",
                "pillar": pillar,
                "title": resolved_title,
                "section": sec_name,
                "text": chunk_text,
                "word_count": wc,
                "url": url,
                "license": "CC BY-SA 4.0",
            }
        )
    return pillar, resolved_title, records


def write_sharded(records: List[dict], output_path: Path, shard_mb: float) -> List[Path]:
    max_bytes = int(shard_mb * 1024 * 1024)
    encoded_lines = [(json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8") for r in records]
    total_bytes = sum(len(b) for b in encoded_lines)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Remove any old shards from previous runs
    stem = output_path.stem
    for old in output_path.parent.glob(f"{stem}_part*.jsonl"):
        old.unlink()

    if total_bytes <= max_bytes:
        with output_path.open("wb") as f:
            for b in encoded_lines:
                f.write(b)
        return [output_path]

    # Auto-shard cleanly
    if output_path.exists():
        output_path.unlink()
    written: List[Path] = []
    part_idx = 1
    cur_bytes = 0
    cur_buf: List[bytes] = []
    for b in encoded_lines:
        if cur_buf and cur_bytes + len(b) > max_bytes:
            part_path = output_path.parent / f"{stem}_part{part_idx}.jsonl"
            with part_path.open("wb") as f:
                f.writelines(cur_buf)
            written.append(part_path)
            part_idx += 1
            cur_buf = []
            cur_bytes = 0
        cur_buf.append(b)
        cur_bytes += len(b)
    if cur_buf:
        part_path = output_path.parent / f"{stem}_part{part_idx}.jsonl"
        with part_path.open("wb") as f:
            f.writelines(cur_buf)
        written.append(part_path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Crawl Sri Lanka Wikipedia categories to expand the CPT dataset."
    )
    parser.add_argument(
        "--core",
        type=Path,
        default=Path("data/cpt/sri_lanka_corpus.jsonl"),
        help="Core corpus JSONL to deduplicate against.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/cpt/sri_lanka_wiki_expanded.jsonl"),
    )
    parser.add_argument(
        "--max-articles",
        type=int,
        default=600,
        help="Maximum total expanded articles to fetch (balanced across 10 pillars).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Concurrent fetch threads (default: 4).",
    )
    parser.add_argument(
        "--shard-mb",
        type=float,
        default=35.0,
        help="Auto-shard output if larger than this many MB (default: 35.0).",
    )
    args = parser.parse_args()

    existing_titles = load_existing_titles(args.core)
    print(f"Loaded {len(existing_titles)} existing titles from {args.core} for deduplication.")

    # Discover candidate titles per pillar
    pillar_candidates: Dict[str, List[str]] = {}
    seen_discovered: Set[str] = set(existing_titles)

    print("\nScanning Wikipedia categories across 10 pillars...")
    for pillar, categories in PILLAR_CATEGORIES.items():
        cands: List[str] = []
        for cat in categories:
            members = list_category_pages(cat, limit=100)
            for title in members:
                key = title.strip().lower()
                if key in seen_discovered:
                    continue
                if not should_keep_title(title, cat):
                    continue
                seen_discovered.add(key)
                cands.append(title)
            time.sleep(0.1)
        pillar_candidates[pillar] = cands
        print(f"  {pillar:<28} {len(cands):>4} new candidates")

    # Select balanced articles up to --max-articles using round-robin across pillars
    # (so pillars with fewer candidates donate their unused budget to deeper pillars)
    selected: List[Tuple[str, str]] = []
    pointers = {p: 0 for p in PILLAR_CATEGORIES}
    pillar_order = list(PILLAR_CATEGORIES.keys())

    while len(selected) < args.max_articles:
        added_round = False
        for pillar in pillar_order:
            idx = pointers[pillar]
            cands = pillar_candidates[pillar]
            if idx < len(cands):
                selected.append((pillar, cands[idx]))
                pointers[pillar] = idx + 1
                added_round = True
                if len(selected) >= args.max_articles:
                    break
        if not added_round:
            break

    print(f"\nFetching {len(selected)} expanded articles with {args.workers} workers...")

    all_records: List[dict] = []
    seen_resolved: Set[str] = set(existing_titles)
    pillar_counts: Dict[str, int] = {}
    completed = 0
    unique_articles = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(process_one, pillar, title) for pillar, title in selected]
        for fut in as_completed(futures):
            completed += 1
            pillar, resolved_title, recs = fut.result()
            res_key = resolved_title.strip().lower()
            if recs and res_key not in seen_resolved:
                seen_resolved.add(res_key)
                all_records.extend(recs)
                pillar_counts[pillar] = pillar_counts.get(pillar, 0) + len(recs)
                unique_articles += 1
            if completed % 50 == 0 or completed == len(selected):
                print(
                    f"  Progress: {completed:>3}/{len(selected)} fetched | "
                    f"{unique_articles} kept articles | {len(all_records)} passages"
                )

    # Sort deterministically by pillar and id
    all_records.sort(key=lambda r: (r["pillar"], r["id"]))
    written_files = write_sharded(all_records, args.output, shard_mb=args.shard_mb)

    total_words = sum(r["word_count"] for r in all_records)
    print(
        f"\nSaved {len(all_records)} expanded passages ({total_words:,} words) "
        f"from {unique_articles} unique articles:"
    )
    for wf in written_files:
        mb = wf.stat().st_size / (1024 * 1024)
        print(f"  -> {wf} ({mb:.2f} MB)")

    print("\nExpanded passages per pillar:")
    for pillar in PILLAR_CATEGORIES:
        print(f"  {pillar:<28} {pillar_counts.get(pillar, 0):>5}")

    return 0 if all_records else 1


if __name__ == "__main__":
    raise SystemExit(main())
