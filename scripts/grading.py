#!/usr/bin/env python3
"""
Shared keyword grader for the closed-book Sri Lanka benchmarks (pure Python, no torch).

score_answer(item, answer) is a drop-in replacement for the v5 scorer in
train_colab_v5.py. Answer and aliases are normalised the same way (case, dashes,
punctuation, number words, ordinals, BCE/CE) and years in the answer also count
as their century. There are no per-item overrides: accepted phrasings belong in
the eval files.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Optional, Tuple

NEGATION_WORDS = {
    "not", "never", "no", "neither", "nor", "wasnt", "werent",
    "isnt", "arent", "didnt", "doesnt", "cannot", "cant",
}

# A negation does not carry across these words ("not Kandy but Anuradhapura").
CONTRAST_WORDS = {"but", "rather", "instead", "however"}

_UNITS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORDINALS = (
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
    "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth"
).split()

CARDINAL = {w: i for i, w in enumerate(_UNITS)}
CARDINAL.update({w: 20 + 10 * i for i, w in enumerate(_TENS)})
ORDINAL = {w: i + 1 for i, w in enumerate(_ORDINALS)}

BREAK = "\x00"
THINK_STRIP_RE = re.compile(r"^<think>.*?</think>\s*", re.DOTALL)
ROMAN_END_RE = re.compile(r"(?:^| )[ivx]+$")
CENTURY_ALIAS_RE = re.compile(r"^(\d{1,2})(?:st|nd|rd|th) century(?: (bce|ce))?$")


def strip_think_tags(text: str) -> str:
    cleaned = THINK_STRIP_RE.sub("", text.strip()).strip()
    if "<think>" in cleaned and "</think>" not in cleaned:
        cleaned = cleaned.replace("<think>", "").strip()
    return cleaned.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()


def _ordinal_suffix(n: int) -> str:
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def _convert_numbers(tokens: List[str]) -> List[str]:
    out: List[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        if tok in _TENS:
            if 0 < CARDINAL.get(nxt, 0) < 10:
                out.append(str(CARDINAL[tok] + CARDINAL[nxt]))
                i += 2
                continue
            if 0 < ORDINAL.get(nxt, 0) < 10:
                out.append(_ordinal_suffix(CARDINAL[tok] + ORDINAL[nxt]))
                i += 2
                continue
        if tok == "hundred" and out and (out[-1] == "a" or re.fullmatch(r"[1-9]", out[-1])):
            prev = out.pop()
            out.append(str((1 if prev == "a" else int(prev)) * 100))
        elif tok in CARDINAL:
            out.append(str(CARDINAL[tok]))
        elif tok in ORDINAL:
            out.append(_ordinal_suffix(ORDINAL[tok]))
        else:
            out.append(tok)
        i += 1
    return out


def _tokenize(text: str) -> List[str]:
    """Normalised words, with BREAK tokens where a negation stops applying."""
    s = unicodedata.normalize("NFKD", text)
    s = re.sub(r"[\u0300-\u036f]", "", s)  # Latin diacritics only; keeps Sinhala/Tamil marks
    s = unicodedata.normalize("NFC", s).lower()
    s = re.sub(r"['\u2018\u2019`\u00b4]", "", s)
    s = re.sub(r"\bb\.\s?c\.(?:\s?e\.)?", "bce ", s)
    s = re.sub(r"\b(?:a\.\s?d\.|c\.\s?e\.)", "ce ", s)
    s = re.sub(r"\bbc\b", "bce", s)
    s = re.sub(r"(?<=\d)\s?ad\b|\bad(?=\s?\d)", " ce ", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = re.sub(r"(?<=\d)(?=(?:bce|ce)\b)", " ", s)
    # "No, it was X" must not negate X.
    s = re.sub(r"(^|[.!?]\s+)(no|yes|actually|incorrect|false)\s*[,:\u2013\u2014-]", r"\1\2 " + BREAK + " ", s)
    # Sentence ends. A period after a single letter is an initial, not a break.
    s = re.sub(r"[!?;]|(?<=\w\w)\.(?!\d)|(?<=[\d)\"\u201d])\.(?!\d)", f" {BREAK} ", s)
    s = "".join(
        ch if ch == BREAK or ch == "." or unicodedata.category(ch)[0] not in "PSZC" else " "
        for ch in s
    )
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s)
    tokens: List[str] = []
    for tok in _convert_numbers(s.split()):
        if tok in CONTRAST_WORDS:
            tokens.append(BREAK)
        tokens.append(tok)
    return tokens


def _join(tokens: List[str]) -> Tuple[str, List[int]]:
    """Return (searchable string, character offsets where a break falls)."""
    words: List[str] = []
    breaks: List[int] = []
    pos = 0
    for tok in tokens:
        if tok == BREAK:
            breaks.append(pos)
            continue
        words.append(tok)
        pos += len(tok) + 1
    return " ".join(words), breaks


def normalize_text(text: str) -> str:
    return _join(_tokenize(text))[0]


def expand_alias(alias: str) -> List[str]:
    """Normalised spellings of an alias."""
    base = normalize_text(alias)
    variants = [base]
    # "161 BCE" is also written "BCE 161".
    m = re.fullmatch(r"(\d+) (bce|ce)", base)
    if m:
        variants.append(f"{m.group(2)} {m.group(1)}")
    return [v for v in dict.fromkeys(variants) if v]


def _find(text: str, alias: str) -> int:
    """First index of alias starting on a word boundary, or -1."""
    pattern = r"(?<!\S)" + re.escape(alias)
    # Numbers, regnal numerals and very short aliases must also end on a boundary.
    if alias[-1].isdigit() or len(alias) <= 3 or ROMAN_END_RE.search(alias):
        pattern += r"(?=s?(?!\S))"
    m = re.search(pattern, text)
    return m.start() if m else -1


def _century_mentions(text: str) -> List[Tuple[int, str, int]]:
    """(century, era, position) for every year written in a normalised answer."""
    found: List[Tuple[int, str, int]] = []

    def add(year: str, era: str, pos: int) -> None:
        y = int(year)
        if y > 0:
            found.append(((y - 1) // 100 + 1, era, pos))

    for m in re.finditer(r"(?<!\S)(?:(\d{2,4}) (?:(?:to|and) )?)?(\d{2,4}) (bce|ce)(?!\S)", text):
        for g in (1, 2):
            if m.group(g):
                add(m.group(g), m.group(3), m.start(g))
    for m in re.finditer(r"(?<!\S)(bce|ce) (\d{2,4})(?!\S)", text):
        add(m.group(2), m.group(1), m.start(2))
    marked = {pos for _, _, pos in found}
    for m in re.finditer(r"(?<!\S)(1\d{3}|20\d{2})s?(?!\S)", text):
        if m.start(1) not in marked:
            add(m.group(1), "ce", m.start(1))
    return found


def _has_local_negation(text: str, breaks: List[int], match_start: int) -> bool:
    start = max([0, match_start - 48] + [b for b in breaks if b <= match_start])
    words = [w for w in text[start:match_start].split() if w.isalpha()]
    return any(w in NEGATION_WORDS for w in words[-5:])


def _alias_position(text: str, centuries: List[Tuple[int, str, int]], alias: str) -> Optional[int]:
    idx = _find(text, alias)
    if idx != -1:
        return idx
    m = CENTURY_ALIAS_RE.match(alias)
    if m:
        for century, era, pos in centuries:
            if century == int(m.group(1)) and (m.group(2) is None or m.group(2) == era):
                return pos
    return None


def score_answer(item: dict, answer: str) -> dict:
    text, breaks = _join(_tokenize(answer))
    centuries = _century_mentions(text)
    if item.get("required_concepts"):
        concept_groups = item["required_concepts"]
        check_neg = bool(item.get("check_negation", True))
        forbidden = item.get("forbidden_concepts", [])
    else:
        concept_groups = [[kw] for kw in item.get("expected_keywords", [])]
        check_neg = True
        forbidden = []

    forbidden_hits = [
        f.lower() for f in forbidden if any(_find(text, v) != -1 for v in expand_alias(f))
    ]
    matched = 0
    for group in concept_groups:
        for variant in (v for alias in group for v in expand_alias(alias)):
            idx = _alias_position(text, centuries, variant)
            if idx is not None and not (check_neg and _has_local_negation(text, breaks, idx)):
                matched += 1
                break

    total = len(concept_groups)
    concept_rate = 0.0 if forbidden_hits else (matched / total if total else 1.0)
    if forbidden_hits:
        strict_pass = False
    elif total <= 2:
        strict_pass = matched == total
    else:
        strict_pass = (matched / total) >= 0.66
    return {
        "matched_concepts": matched,
        "total_concepts": total,
        "concept_rate": concept_rate,
        "forbidden_hits": forbidden_hits,
        "strict_pass": strict_pass,
    }
