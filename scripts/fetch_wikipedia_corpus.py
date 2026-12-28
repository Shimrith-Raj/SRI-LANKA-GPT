#!/usr/bin/env python3
"""
Fetch and clean a curated Sri Lanka Wikipedia corpus for Continued Pretraining (CPT).

Queries the official English Wikipedia MediaWiki API (respecting polite User-Agent
and rate limits), strips trailing boilerplate sections, chunks articles into
~400-850 word passages with section headers preserved, and writes JSONL output to:
    data/cpt/sri_lanka_corpus.jsonl

Each output record follows the schema:
    id, pillar, title, section, text, word_count, url, license ("CC BY-SA 4.0")
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
from urllib.parse import quote

import requests

API_URL = "https://en.wikipedia.org/w/api.php"
USER_AGENT = (
    "SRI-LANKA-GPT-DatasetBuilder/1.0 "
    "(https://github.com/Shimrith-Raj/SRI-LANKA-GPT)"
)

BOILERPLATE_HEADINGS = {
    "see also",
    "references",
    "external links",
    "further reading",
    "notes",
    "bibliography",
    "sources",
    "citations",
    "footnotes",
    "works cited",
    "gallery",
    "notes and references",
    "citations and notes",
    "reference list",
    "literature",
}

# Curated ~155 high-value Sri Lanka Wikipedia articles across all 10 pillars.
PILLAR_ARTICLES: Dict[str, List[str]] = {
    "ancient_medieval_history": [
        "History of Sri Lanka",
        "Prehistory of Sri Lanka",
        "Balangoda Man",
        "Prince Vijaya",
        "Kingdom of Tambapanni",
        "Anuradhapura period",
        "Anuradhapura",
        "Kingdom of Anuradhapura",
        "Devanampiya Tissa of Anuradhapura",
        "Dutugamunu",
        "Elara (Chola king)",
        "Mahavamsa",
        "Culavamsa",
        "Dipavamsa",
        "Kingdom of Polonnaruwa",
        "Vijayabahu I of Polonnaruwa",
        "Parakramabahu I",
        "Nissanka Malla of Polonnaruwa",
        "Kingdom of Dambadeniya",
        "Kingdom of Yapahuwa",
        "Kingdom of Kurunegala",
        "Kingdom of Gampola",
        "Kingdom of Kotte",
        "Parakramabahu VI",
        "Kingdom of Sitawaka",
        "Kingdom of Kandy",
        "Jaffna kingdom",
        "Ancient irrigation in Sri Lanka",
        "Parakrama Samudra",
    ],
    "colonial_modern_history": [
        "Portuguese Ceylon",
        "Dutch Ceylon",
        "British Ceylon",
        "Kandyan Convention",
        "Matale rebellion",
        "Uva rebellion of 1817–1818",
        "Colebrooke–Cameron Commission",
        "Donoughmore Constitution",
        "Soulbury Constitution",
        "Sri Lankan independence movement",
        "Dominion of Ceylon",
        "D. S. Senanayake",
        "S. W. R. D. Bandaranaike",
        "Sirimavo Bandaranaike",
        "J. R. Jayewardene",
        "1972 Constitution of Sri Lanka",
        "1978 Constitution of Sri Lanka",
        "Sri Lankan Civil War",
        "2004 Indian Ocean earthquake and tsunami",
        "Sri Lankan economic crisis (2019–2024)",
        "2022 Sri Lankan protests",
        "List of prime ministers of Sri Lanka",
        "List of presidents of Sri Lanka",
    ],
    "geography_climate": [
        "Geography of Sri Lanka",
        "Sri Lanka",
        "Climate of Sri Lanka",
        "Provinces of Sri Lanka",
        "Districts of Sri Lanka",
        "Western Province, Sri Lanka",
        "Central Province, Sri Lanka",
        "Southern Province, Sri Lanka",
        "Northern Province, Sri Lanka",
        "Eastern Province, Sri Lanka",
        "Mahaweli River",
        "Kelani River",
        "Pidurutalagala",
        "Knuckles Mountain Range",
        "Palk Strait",
        "Adam's Bridge",
        "Colombo",
        "Sri Jayawardenepura Kotte",
        "Kandy",
        "Jaffna",
        "Galle",
        "Trincomalee",
        "Hambantota",
    ],
    "cuisine_food": [
        "Sri Lankan cuisine",
        "Appam",
        "Idiyappam",
        "Kottu",
        "Kiribath",
        "Lamprais",
        "Pol sambol",
        "Watalappam",
        "Ceylon tea",
        "Cinnamomum verum",
        "Pittus",
        "Ambul thiyal",
        "Gotukola",
        "Kola kenda",
        "Toddy",
        "Arrack",
    ],
    "culture_arts_festivals": [
        "Culture of Sri Lanka",
        "Sinhalese and Tamil New Year",
        "Vesak",
        "Kandy Esala Perahera",
        "Poson",
        "Thai Pongal",
        "Kandyan dance",
        "Low country dance",
        "Music of Sri Lanka",
        "Baila",
        "Cinema of Sri Lanka",
        "Lester James Peries",
        "Sri Lankan literature",
        "Martin Wickramasinghe",
        "Traditional masks of Sri Lanka",
        "Batik",
        "Architecture of Sri Lanka",
        "Geoffrey Bawa",
    ],
    "religions_philosophy": [
        "Religion in Sri Lanka",
        "Buddhism in Sri Lanka",
        "Theravada",
        "Hinduism in Sri Lanka",
        "Islam in Sri Lanka",
        "Christianity in Sri Lanka",
        "Temple of the Tooth",
        "Jaya Sri Maha Bodhi",
        "Adam's Peak",
        "Kataragama temple",
        "Nallur Kandaswamy temple",
        "Mihintale",
        "Kelaniya Raja Maha Vihara",
    ],
    "unesco_landmarks": [
        "List of World Heritage Sites in Sri Lanka",
        "Sigiriya",
        "Galle Fort",
        "Polonnaruwa",
        "Dambulla cave temple",
        "Sinharaja Forest Reserve",
        "Central Highlands of Sri Lanka",
        "Ruwanwelisaya",
        "Jetavanaramaya",
        "Abhayagiri Vihāra",
        "Yapahuwa",
        "Koneswaram temple",
        "Nine Arch Bridge",
        "Lotus Tower",
    ],
    "wildlife_biodiversity": [
        "Wildlife of Sri Lanka",
        "Sri Lankan elephant",
        "Sri Lankan leopard",
        "Sri Lankan sloth bear",
        "Toque macaque",
        "Purple-faced langur",
        "Sri Lanka blue magpie",
        "Sri Lankan junglefowl",
        "Yala National Park",
        "Wilpattu National Park",
        "Udawalawe National Park",
        "Horton Plains National Park",
        "Minneriya National Park",
        "Kumana National Park",
        "Bundala National Park",
        "Sinharaja Forest Reserve",
    ],
    "people_languages_society": [
        "Demographics of Sri Lanka",
        "Sinhalese people",
        "Sri Lankan Tamils",
        "Indian Tamils of Sri Lanka",
        "Sri Lankan Moors",
        "Burgher people",
        "Vedda",
        "Sinhala language",
        "Tamil language",
        "Sri Lankan English",
        "Education in Sri Lanka",
        "C. W. W. Kannangara",
        "Healthcare in Sri Lanka",
        "Cricket in Sri Lanka",
        "Sri Lanka national cricket team",
        "1996 Cricket World Cup",
        "Muttiah Muralitharan",
        "Kumar Sangakkara",
        "Arthur C. Clarke",
    ],
    "economy_governance_symbols": [
        "Economy of Sri Lanka",
        "Politics of Sri Lanka",
        "Parliament of Sri Lanka",
        "President of Sri Lanka",
        "Prime Minister of Sri Lanka",
        "Supreme Court of Sri Lanka",
        "Central Bank of Sri Lanka",
        "Sri Lankan rupee",
        "Flag of Sri Lanka",
        "National anthem of Sri Lanka",
        "Emblem of Sri Lanka",
        "Port of Colombo",
        "Tourism in Sri Lanka",
        "Garment industry in Sri Lanka",
        "Agriculture in Sri Lanka",
        "Gem mining in Sri Lanka",
    ],
}

HEADING_RE = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$", re.MULTILINE)
WHITESPACE_RE = re.compile(r"[ \t]+")
BLANK_LINES_RE = re.compile(r"\n{3,}")


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    return session


def api_get(session: requests.Session, params: dict, max_retries: int = 4) -> dict:
    delay = 1.0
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


def fetch_batch(session: requests.Session, titles: List[str]) -> Dict[str, Tuple[str, str]]:
    """
    Fetch plaintext Wikipedia extracts for a batch of titles.
    Returns mapping: requested_title -> (resolved_title, extract_text).
    Falls back to single-title requests if MediaWiki enforces exlimit=1.
    """
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,
        "exlimit": "max",
        "redirects": 1,
        "format": "json",
        "formatversion": 2,
        "titles": "|".join(titles),
    }
    data = api_get(session, params)
    query = data.get("query", {})

    norm_map = {item["from"]: item["to"] for item in query.get("normalized", [])}
    redir_map = {item["from"]: item["to"] for item in query.get("redirects", [])}

    pages_by_title: Dict[str, str] = {}
    for page in query.get("pages", []):
        if page.get("missing"):
            continue
        extract = page.get("extract", "")
        if extract:
            pages_by_title[page["title"]] = extract

    def resolve(title: str) -> str:
        cur = norm_map.get(title, title)
        seen = set()
        while cur in redir_map and cur not in seen:
            seen.add(cur)
            cur = redir_map[cur]
        return cur

    results: Dict[str, Tuple[str, str]] = {}
    missing_extract: List[str] = []

    for req_title in titles:
        resolved = resolve(req_title)
        if resolved in pages_by_title:
            results[req_title] = (resolved, pages_by_title[resolved])
        else:
            missing_extract.append(req_title)

    # Fetch any titles whose extract was omitted by MediaWiki's exlimit=1 rule
    for req_title in missing_extract:
        single_params = {
            "action": "query",
            "prop": "extracts",
            "explaintext": 1,
            "exlimit": 1,
            "redirects": 1,
            "format": "json",
            "formatversion": 2,
            "titles": req_title,
        }
        try:
            single_data = api_get(session, single_params)
            for page in single_data.get("query", {}).get("pages", []):
                if not page.get("missing") and page.get("extract"):
                    results[req_title] = (page["title"], page["extract"])
            time.sleep(0.12)
        except requests.RequestException as exc:
            print(f"  [WARN] Failed to fetch '{req_title}': {exc}", file=sys.stderr)

    return results


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\u00a0", " ", text)
    lines = [WHITESPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


def split_sections(extract: str) -> List[Tuple[str, str]]:
    """
    Split a Wikipedia plaintext extract into (section_name, section_body) tuples,
    stopping/skipping trailing boilerplate sections.
    """
    matches = list(HEADING_RE.finditer(extract))
    sections: List[Tuple[str, str]] = []

    intro = clean_text(extract[: matches[0].start()] if matches else extract)
    if intro:
        sections.append(("Overview", intro))

    for idx, match in enumerate(matches):
        level = len(match.group(1))
        heading = match.group(2).strip()
        heading_lower = heading.lower()

        if heading_lower in BOILERPLATE_HEADINGS:
            if level == 2:
                # Top-level boilerplate marks the end of substantive content
                break
            continue

        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(extract)
        body = clean_text(extract[start:end])
        if body:
            sections.append((heading, body))

    return sections


def chunk_section(
    title: str,
    section: str,
    body: str,
    min_words: int = 80,
    target_min: int = 400,
    target_max: int = 850,
) -> List[Tuple[str, str]]:
    """
    Chunk a section body into ~400-850 word passages while keeping paragraphs intact
    and prefixing each passage with a `# <Title> — <Section>` header.
    """
    paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
    if not paragraphs:
        return []

    raw_chunks: List[str] = []
    current_paras: List[str] = []
    current_words = 0

    for para in paragraphs:
        p_words = len(para.split())
        # If a single paragraph is extraordinarily long, split on sentences
        if p_words > target_max:
            if current_paras:
                raw_chunks.append("\n\n".join(current_paras))
                current_paras = []
                current_words = 0
            sentences = re.split(r"(?<=[.!?])\s+", para)
            sent_buf: List[str] = []
            sent_words = 0
            for sent in sentences:
                sw = len(sent.split())
                if sent_buf and sent_words + sw > target_max:
                    raw_chunks.append(" ".join(sent_buf))
                    sent_buf = [sent]
                    sent_words = sw
                else:
                    sent_buf.append(sent)
                    sent_words += sw
            if sent_buf:
                raw_chunks.append(" ".join(sent_buf))
            continue

        if current_paras and current_words + p_words > target_max:
            raw_chunks.append("\n\n".join(current_paras))
            current_paras = [para]
            current_words = p_words
        else:
            current_paras.append(para)
            current_words += p_words

        if current_words >= target_min:
            # Wait for next paragraph unless close to max; natural break ok
            if current_words >= (target_min + target_max) // 2:
                raw_chunks.append("\n\n".join(current_paras))
                current_paras = []
                current_words = 0

    if current_paras:
        chunk_text = "\n\n".join(current_paras)
        # Merge a tiny trailing chunk into previous chunk if it fits reasonably
        if raw_chunks and current_words < min_words:
            prev_words = len(raw_chunks[-1].split())
            if prev_words + current_words <= target_max + 200:
                raw_chunks[-1] = raw_chunks[-1] + "\n\n" + chunk_text
            else:
                raw_chunks.append(chunk_text)
        else:
            raw_chunks.append(chunk_text)

    formatted: List[Tuple[str, str]] = []
    for chunk in raw_chunks:
        if len(chunk.split()) < 35:
            continue
        header = f"# {title} — {section}"
        formatted.append((section, f"{header}\n\n{chunk}"))
    return formatted


def wiki_url(title: str) -> str:
    return f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"


def deduplicate_articles(pillar_articles: Dict[str, List[str]]) -> List[Tuple[str, str]]:
    """Keep unique titles across pillars (first pillar assignment wins)."""
    seen = set()
    items: List[Tuple[str, str]] = []
    for pillar, titles in pillar_articles.items():
        for title in titles:
            key = title.strip().lower()
            if key in seen:
                continue
            seen.add(key)
            items.append((pillar, title.strip()))
    return items


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch curated Sri Lanka Wikipedia articles into CPT JSONL."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/cpt/sri_lanka_corpus.jsonl"),
        help="Output JSONL path (default: data/cpt/sri_lanka_corpus.jsonl)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of articles to fetch (for quick testing).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Titles per MediaWiki API batch request (default: 10).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.35,
        help="Seconds to wait between batches (default: 0.35).",
    )
    args = parser.parse_args()

    articles = deduplicate_articles(PILLAR_ARTICLES)
    if args.limit is not None:
        articles = articles[: args.limit]

    print(f"Fetching {len(articles)} curated Sri Lanka Wikipedia articles...")
    session = make_session()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    records: List[dict] = []
    fetched_resolved_titles = set()
    missing_titles: List[str] = []
    pillar_counts: Dict[str, int] = {}

    for start in range(0, len(articles), args.batch_size):
        batch = articles[start : start + args.batch_size]
        batch_titles = [t for _, t in batch]
        batch_pillars = {t: p for p, t in batch}

        print(
            f"[{start + 1:>3}-{min(start + args.batch_size, len(articles)):>3}/{len(articles)}] "
            f"Fetching batch of {len(batch_titles)} articles..."
        )
        try:
            fetched = fetch_batch(session, batch_titles)
        except requests.RequestException as exc:
            print(f"  [ERROR] Batch failed: {exc}", file=sys.stderr)
            missing_titles.extend(batch_titles)
            continue

        for req_title in batch_titles:
            if req_title not in fetched:
                missing_titles.append(req_title)
                continue

            resolved_title, extract = fetched[req_title]
            res_key = resolved_title.lower()
            if res_key in fetched_resolved_titles:
                continue
            fetched_resolved_titles.add(res_key)

            pillar = batch_pillars[req_title]
            sections = split_sections(extract)
            article_chunks: List[Tuple[str, str]] = []

            for sec_name, sec_body in sections:
                article_chunks.extend(chunk_section(resolved_title, sec_name, sec_body))

            # Fallback: if all sections were tiny, merge them into one passage
            if not article_chunks and sections:
                merged = "\n\n".join(f"## {s}\n{b}" for s, b in sections)
                if len(merged.split()) >= 35:
                    article_chunks.append(("Overview", f"# {resolved_title}\n\n{merged}"))

            url = wiki_url(resolved_title)
            for c_idx, (sec_name, chunk_text) in enumerate(article_chunks, start=1):
                wc = len(chunk_text.split())
                slug = re.sub(r"[^a-z0-9]+", "_", resolved_title.lower()).strip("_")
                rec_id = f"{pillar}__{slug}__{c_idx:03d}"
                records.append(
                    {
                        "id": rec_id,
                        "pillar": pillar,
                        "title": resolved_title,
                        "section": sec_name,
                        "text": chunk_text,
                        "word_count": wc,
                        "url": url,
                        "license": "CC BY-SA 4.0",
                    }
                )
                pillar_counts[pillar] = pillar_counts.get(pillar, 0) + 1

        if start + args.batch_size < len(articles):
            time.sleep(args.delay)

    with args.output.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total_words = sum(r["word_count"] for r in records)
    print(f"\nSaved {len(records)} passages ({total_words:,} words) from "
          f"{len(fetched_resolved_titles)} unique articles -> {args.output}")
    print("\nPassages per pillar:")
    for pillar in PILLAR_ARTICLES:
        print(f"  {pillar:<28} {pillar_counts.get(pillar, 0):>5}")

    if missing_titles:
        print(f"\n[WARN] {len(missing_titles)} titles returned no extract:")
        for t in missing_titles:
            print(f"  - {t}")

    return 0 if records else 1


if __name__ == "__main__":
    raise SystemExit(main())
