#!/usr/bin/env python3
"""
V6 data generation: an open teacher model (vLLM) turns the fact bank into training data.

Target metric is "fully correct" (no false or unsupported claims), so every generated
item may use only the facts of its source record and is verified before it is kept.

Stages (each appends to <out>/<stage>.jsonl and skips ids already there):
  normalize, rewrite, pairs, short_sft, false_premise, verify

Colab:  python colab_datagen_v6.py --facts fact_bank.jsonl --out /content/drive/MyDrive/.../out
Local:  python scripts/colab_datagen_v6.py --backend mock --limit 20 --out <scratch dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"  # bf16: Qwen/Qwen3-30B-A3B-Instruct-2507
STAGES = ["normalize", "rewrite", "pairs", "short_sft", "false_premise", "verify"]
LOW_TEMP, MID_TEMP, HIGH_TEMP = 0.2, 0.5, 0.8
WORDS_PER_FACT = 20  # V6.1: passage length scales with the facts, so thin facts are not padded
PASSAGE_MIN_WORDS, PASSAGE_MAX_WORDS = 30, 170  # prompt asks 50-150; short facts may run under
ANSWER_MAX_WORDS = 40
PAIR_SEED = 2026

STYLES = [
    ("encyclopedia", "an encyclopedia entry"),
    ("narrative", "a narrative account"),
    ("timeline", "a timeline; use only dates that appear in the facts, and order undated facts plainly"),
    ("textbook", "a school textbook paragraph"),
    ("exam_note", "an exam revision note"),
    ("travel_guide", "a travel guide paragraph, with no invented sights, advice or opinions"),
    ("dialogue", "a short dialogue between a student and a teacher"),
    ("list", "a list of points under a one-line heading"),
    ("disambiguation", ""),  # built per record
]
EXTRA_STYLES = [
    ("faq", "a short FAQ with questions and answers"),
    ("lecture", "lecture notes spoken by a teacher"),
    ("profile", "a reference profile that summarises the subject"),
]
NO_CONFUSER_STYLE = ("summary", "a plain summary for a general reader")

GROUNDING = (
    "Use ONLY the facts given below. Do not add any date, number, name, place, cause, "
    "comparison, adjective of praise or background that is not stated in them, even if you "
    "believe it is true. Do not guess. If the facts are thin, write less. "
    "No descriptive filler either: phrases such as 'a period marked by challenges', 'often includes', "
    "'is famous for', 'plays an important role' or 'rich heritage' count as added claims. "
    "Reply with JSON only, no other text."
)


# ---------------------------------------------------------------- text helpers

def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"[-\u2010-\u2015/]", " ", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return " ".join(text.split())


def contains(haystack: str, needle: str) -> bool:
    n = norm(needle)
    return bool(n) and f" {n} " in f" {norm(haystack)} "


def numbers(text: str) -> set[str]:
    text = re.sub(r"(?m)^\s*\d{1,2}[.)]\s+", "", str(text))  # list markers are not claims
    return {n.replace(",", "") for n in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)}


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", text.strip()) if s.strip()]


def is_yes_no(short: str) -> bool:
    return norm(short) in {"yes", "no"}


def seeded(key: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{PAIR_SEED}:{key}".encode()).hexdigest()[:16], 16))


def bullet(facts: list[str]) -> str:
    return "\n".join(f"- {f}" for f in facts)


def first_json(text: str):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    dec = json.JSONDecoder(strict=False)
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def clean_str(value) -> str:
    return value.strip() if isinstance(value, str) else ""


# ---------------------------------------------------------------- IO

def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"  warning: skipping a broken line in {path.name}")
    return rows


def append_jsonl(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    # A disconnect can leave a half line; start the next row on a fresh one.
    torn = False
    if path.exists() and path.stat().st_size:
        with path.open("rb") as f:
            f.seek(-1, 2)
            torn = f.read(1) != b"\n"
    with path.open("a", encoding="utf-8", newline="\n") as f:
        if torn:
            f.write("\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- backends

class MockBackend:
    """Returns each job's canned reply so the plumbing runs without a GPU."""

    def generate(self, jobs: list[dict], temperature: float, max_tokens: int):
        return [(j["mock"], len(j["mock"]) // 4) for j in jobs]


class VllmBackend:
    def __init__(self, model: str):
        from vllm import LLM, SamplingParams

        self.SamplingParams = SamplingParams
        self.llm = LLM(model=model, max_model_len=4096, gpu_memory_utilization=0.90, seed=0)

    def generate(self, jobs: list[dict], temperature: float, max_tokens: int):
        params = self.SamplingParams(temperature=temperature, top_p=0.95, max_tokens=max_tokens)
        outs = self.llm.chat(
            [j["messages"] for j in jobs],
            params,
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=True,
        )
        return [(o.outputs[0].text, len(o.outputs[0].token_ids)) for o in outs]


def job(jid: str, user: str, mock: dict) -> dict:
    return {
        "id": jid,
        "messages": [
            {"role": "system", "content": "You are a careful data writer. " + GROUNDING},
            {"role": "user", "content": user},
        ],
        "mock": json.dumps(mock, ensure_ascii=False),
    }


class Runner:
    def __init__(self, args, backend, out: Path):
        self.args, self.backend, self.out = args, backend, out
        self.tokens: Counter = Counter()

    def ask(self, stage: str, jobs: list[dict], temperature: float, max_tokens: int, parse) -> dict:
        """Run jobs, parse JSON, retry failures once. Returns {id: parsed}."""
        done: dict = {}
        pending = jobs
        for _attempt in range(2):
            if not pending:
                break
            failed = []
            for j, (text, n_tok) in zip(pending, self.backend.generate(pending, temperature, max_tokens)):
                self.tokens[stage] += n_tok
                obj = first_json(text)
                value = parse(j["id"], obj) if obj is not None else None
                if value is None:
                    failed.append(j)
                else:
                    done[j["id"]] = value
            pending = failed
        if pending:
            print(f"  [{stage}] skipped {len(pending)} unparsable, e.g. {pending[0]['id']}")
            append_jsonl(self.out / "skipped.jsonl", [{"stage": stage, "id": j["id"]} for j in pending])
        return done

    def run_stage(self, stage: str, jobs: list[dict], temperature: float, max_tokens: int, parse, post=None):
        path = self.out / f"{stage}.jsonl"
        seen = {r["id"] for r in read_jsonl(path)}
        todo = [j for j in jobs if j["id"] not in seen]
        print(f"[{stage}] {len(jobs)} total, {len(jobs) - len(todo)} already done, {len(todo)} to run")
        # Write after every chunk so a disconnect loses at most one chunk.
        for i in range(0, len(todo), self.args.chunk):
            results = self.ask(stage, todo[i : i + self.args.chunk], temperature, max_tokens, parse)
            rows = list(results.values())
            append_jsonl(path, post(rows) if post else rows)
        print(f"[{stage}] tokens generated this run: {self.tokens[stage]:,}")


# ---------------------------------------------------------------- stages

def stage_normalize(run: Runner, facts: list[dict]) -> None:
    by_id = {f["id"]: f for f in facts}
    jobs = []
    for f in facts:
        user = (
            f"QUESTION: {f['question']}\nANSWER: {f['answer']}\n\n"
            "Split the ANSWER into short atomic fact sentences. Each sentence must stand alone, "
            f"name its subject ({f['entity']}) instead of using he/she/it, and state one claim. "
            "Never turn an assumption inside the question into a fact when the answer denies it. "
            "Also give short_answer: the few words from the ANSWER that directly answer the "
            "question (copied exactly), and key_terms: 2-5 names or terms copied from the text.\n"
            'JSON: {"atomic_facts": ["..."], "short_answer": "...", "key_terms": ["..."]}'
        )
        jobs.append(job(f["id"], user, {
            "atomic_facts": sentences(f["answer"]),
            "short_answer": f["short_answer"],
            "key_terms": [f["entity"]],
        }))

    def parse(jid, obj):
        f = by_id[jid]
        source = f"{f['question']} {f['answer']}"
        atoms = [clean_str(a) for a in obj.get("atomic_facts") or [] if clean_str(a)]
        if not atoms:
            return None
        if any(numbers(a) - numbers(source) for a in atoms):
            atoms = sentences(f["answer"])
        short = f["short_answer"].strip()
        if not short:  # only accept a model-made short answer that is copied from the record
            cand = clean_str(obj.get("short_answer")).rstrip(".")
            if cand and len(cand.split()) <= 12 and contains(f["answer"], cand):
                short = cand
        terms = [clean_str(t) for t in obj.get("key_terms") or []]
        terms = [t for t in terms if len(norm(t)) > 2 and contains(source, t)]
        terms = list(dict.fromkeys([f["entity"], *terms]))
        return {"id": jid, "atomic_facts": atoms, "short_answer": short, "key_terms": terms}

    def check(rows):
        """Everything downstream trusts the atomic facts, so check them against the record."""
        cjobs = [
            job(
                r["id"],
                f"ORIGINAL ANSWER: {by_id[r['id']]['answer']}\n\nSENTENCES:\n{bullet(r['atomic_facts'])}\n\n"
                "Is every claim in the SENTENCES stated in the ORIGINAL ANSWER, with nothing added, "
                'changed or reversed?\nJSON: {"verdict": "PASS" or "FAIL"}',
                {"verdict": "PASS"},
            )
            for r in rows
        ]
        verdicts = run.ask("normalize", cjobs, LOW_TEMP, 50, parse_verdict)
        for r in rows:
            if verdicts.get(r["id"], {}).get("verdict") != "PASS":
                r["atomic_facts"] = sentences(by_id[r["id"]]["answer"])  # verbatim fallback
                r["fallback"] = True
        return rows

    run.run_stage("normalize", jobs, LOW_TEMP, 700, parse, post=check)


def mock_passage(facts: list[str]) -> str:
    text = " ".join(facts)
    while len(text.split()) < PASSAGE_MIN_WORDS:
        text += " " + " ".join(facts)
    return " ".join(text.split()[:PASSAGE_MAX_WORDS])


def usable_confusers(fact: dict, norm_row: dict) -> list[str]:
    known = " ".join([fact["entity"], fact["question"], fact["answer"], *norm_row["atomic_facts"]])
    return [
        c for c in fact["confusers"]
        if c and not contains(known, c) and not contains(c, fact["entity"])
    ][:2]


def stage_rewrite(run: Runner, facts: list[dict], normed: dict, single: set[str]) -> None:
    jobs, meta = [], {}
    for f in facts:
        n = normed.get(f["id"])
        if not n:
            continue
        confusers = usable_confusers(f, n)
        styles = list(STYLES)
        if f["id"] in single:
            styles += EXTRA_STYLES
        for i, (style, desc) in enumerate(styles):
            used_confusers: list[str] = []
            if style == "disambiguation":
                if confusers:
                    used_confusers = confusers
                    desc = (
                        f'a disambiguation passage: "{f["entity"]}, not to be confused with '
                        f'{" or ".join(confusers)}, ...". Use those other names only to say they are '
                        "different; say nothing else about them"
                    )
                else:
                    style, desc = NO_CONFUSER_STYLE
            jid = f"{f['id']}::b{i:02d}"
            order = list(n["atomic_facts"])
            seeded(jid).shuffle(order)
            hi = max(PASSAGE_MIN_WORDS + 10, min(150, WORDS_PER_FACT * len(order) + 20))
            lo = max(PASSAGE_MIN_WORDS, min(50, hi - 30))
            user = (
                f"SUBJECT: {f['entity']}\nFACTS:\n{bullet(order)}\n\n"
                f"Write {desc}, {lo} to {hi} words, about the subject. Name the subject. Cover the facts "
                "in your own wording. Every sentence must restate one of the facts; stop when the facts "
                "run out rather than pad.\n"
                'JSON: {"passage": "..."}'
            )
            lead = f"{f['entity']}, not to be confused with {' or '.join(used_confusers)}. " if used_confusers else f"{f['entity']}. "
            jobs.append(job(jid, user, {"passage": lead + mock_passage(order)}))
            meta[jid] = {"id": jid, "fact_id": f["id"], "style": style, "confusers": used_confusers}

    def parse(jid, obj):
        text = clean_str(obj.get("passage"))
        return {**meta[jid], "text": text} if text else None

    run.run_stage("rewrite", jobs, MID_TEMP, 450, parse)


def make_pairs(facts: list[dict], target: int) -> list[tuple[dict, dict]]:
    rng = random.Random(PAIR_SEED)
    by_pillar: dict[str, list[dict]] = defaultdict(list)
    for f in facts:
        by_pillar[f["pillar"]].append(f)
    total, seen, pairs = len(facts), set(), []
    for pillar in sorted(by_pillar):
        pool = by_pillar[pillar]
        want = round(target * len(pool) / total)
        got = tries = 0
        while got < want and tries < want * 20 and len(pool) > 1:
            tries += 1
            a, b = rng.sample(pool, 2)
            key = frozenset((a["id"], b["id"]))
            if a["entity"] == b["entity"] or key in seen:
                continue
            seen.add(key)
            pairs.append((a, b))
            got += 1
    return pairs


def stage_pairs(run: Runner, facts: list[dict], normed: dict, target: int) -> None:
    jobs, meta = [], {}
    for a, b in make_pairs([f for f in facts if f["id"] in normed], target):
        jid = f"pair::{a['id']}::{b['id']}"
        fa, fb = normed[a["id"]]["atomic_facts"], normed[b["id"]]["atomic_facts"]
        user = (
            f"SUBJECT A: {a['entity']}\nFACTS A:\n{bullet(fa)}\n\n"
            f"SUBJECT B: {b['entity']}\nFACTS B:\n{bullet(fb)}\n\n"
            "Write one passage of 50 to 150 words that presents both subjects together. Name both. "
            "Do not claim any link between them (influence, order in time, distance, similarity, "
            "cause) unless the facts themselves state it. Keep each subject's facts with that subject.\n"
            'JSON: {"passage": "..."}'
        )
        jobs.append(job(jid, user, {"passage": f"{a['entity']} and {b['entity']}. " + mock_passage(fa[:2] + fb[:2])}))
        meta[jid] = {"id": jid, "fact_ids": [a["id"], b["id"]], "pillar": a["pillar"]}

    def parse(jid, obj):
        text = clean_str(obj.get("passage"))
        return {**meta[jid], "text": text} if text else None

    run.run_stage("pairs", jobs, HIGH_TEMP, 450, parse)


def stage_short_sft(run: Runner, facts: list[dict], normed: dict) -> None:
    jobs = []
    for f in facts:
        n = normed.get(f["id"])
        if not n:
            continue
        short = n["short_answer"]
        lead = (
            f'Each answer must begin with the short answer, written exactly as "{short}". '
            if short else "Each answer must open with the direct answer. "
        )
        user = (
            f"ORIGINAL QUESTION: {f['question']}\nFACTS:\n{bullet(n['atomic_facts'])}\n\n"
            "Write 2 differently worded user questions that ask the same thing as the original "
            "question (same meaning, same yes/no direction, subject named), each with an answer of "
            f"1 or 2 sentences, at most {ANSWER_MAX_WORDS} words. {lead}"
            "Add at most one supporting detail from the facts. No filler.\n"
            'JSON: {"items": [{"question": "...", "answer": "..."}, {"question": "...", "answer": "..."}]}'
        )
        answer = " ".join((f"{short}. " if short else "").split() + n["atomic_facts"][0].split()[:25])
        jobs.append(job(f["id"], user, {"items": [
            {"question": f["question"], "answer": answer},
            {"question": f"Can you tell me: {f['question']}", "answer": answer},
        ]}))

    def parse(jid, obj):
        items = [
            {"question": clean_str(i.get("question")), "answer": clean_str(i.get("answer"))}
            for i in (obj.get("items") or []) if isinstance(i, dict)
        ]
        items = [i for i in items if i["question"] and i["answer"]][:2]
        return {"id": jid, "items": items} if items else None

    run.run_stage("short_sft", jobs, HIGH_TEMP, 350, parse)


def stage_false_premise(run: Runner, facts: list[dict], normed: dict, target: int) -> None:
    eligible = []
    for f in facts:
        n = normed.get(f["id"])
        if not n or not n["short_answer"] or is_yes_no(n["short_answer"]):
            continue
        confusers = usable_confusers(f, n)
        if confusers:
            eligible.append((f, n, confusers[0]))
    eligible.sort(key=lambda e: seeded("fp:" + e[0]["id"]).random())
    jobs, fp_confuser = [], {}
    for f, n, confuser in eligible[:target]:
        short = n["short_answer"]
        user = (
            f"ORIGINAL QUESTION: {f['question']}\nCORRECT ANSWER: {short}\nFACTS:\n{bullet(n['atomic_facts'])}\n"
            f"WRONG NAME: {confuser}\n\n"
            "Write one natural user question that contains the WRONG NAME word for word and wrongly assumes it "
            "where the facts show "
            "something else (for example 'When did Dutugamunu build Sigiriya?' when Kashyapa I built it). "
            "Then correct the premise in at most "
            f'{ANSWER_MAX_WORDS} words, including the exact text "{short}", with no claim that is not in '
            "the facts. Say nothing about the wrong name beyond that the premise is wrong. If the facts do "
            'not clearly prove the assumption false, reply {"skip": true}.\n'
            'JSON: {"question": "...", "answer": "..."}'
        )
        fp_confuser[f["id"]] = confuser
        jobs.append(job(f["id"], user, {
            "question": f"Why is {confuser} the answer to this: {f['question']}",
            "answer": f"That premise is wrong; the correct answer is {short}.",
        }))

    def parse(jid, obj):
        if obj.get("skip"):
            return {"id": jid, "skip": True}
        q, a = clean_str(obj.get("question")), clean_str(obj.get("answer"))
        return {"id": jid, "question": q, "answer": a, "confuser": fp_confuser.get(jid, "")} if q and a else None

    run.run_stage("false_premise", jobs, MID_TEMP, 250, parse)


def parse_verdict(jid, obj):
    verdict = str(obj.get("verdict", "")).strip().upper()
    return {"id": jid, "verdict": verdict} if verdict in {"PASS", "FAIL"} else None


def string_check(item: dict, facts: dict, normed: dict) -> str:
    """Cheap deterministic checks. Returns the failure reason, or ''."""
    ns = [normed[i] for i in item["fact_ids"]]
    allowed = " ".join(
        " ".join([facts[i]["entity"], facts[i]["question"], facts[i]["answer"], *normed[i]["atomic_facts"]])
        for i in item["fact_ids"]
    ) + " " + " ".join(item.get("confusers", []))
    if numbers(item["text"]) - numbers(allowed):
        return "new_number"
    if item["kind"] in ("rewrite", "pairs"):
        words = len(item["text"].split())
        if not PASSAGE_MIN_WORDS <= words <= PASSAGE_MAX_WORDS:
            return "length"
        if not all(any(contains(item["text"], t) for t in n["key_terms"]) for n in ns):
            return "no_key_term"
    else:
        if len(item["text"].split()) > ANSWER_MAX_WORDS:
            return "length"
        short = ns[0]["short_answer"]
        if short and not contains(item["text"], short):
            return "no_short_answer"
        if item["kind"] == "false_premise" and item.get("confuser") and not contains(item["question"], item["confuser"]):
            return "no_wrong_name"
    return ""


def collect_items(out: Path) -> list[dict]:
    """Flatten B/C/D/E into checkable items."""
    items = []
    for r in read_jsonl(out / "rewrite.jsonl"):
        items.append({"id": r["id"], "kind": "rewrite", "fact_ids": [r["fact_id"]],
                      "text": r["text"], "confusers": r.get("confusers", [])})
    for r in read_jsonl(out / "pairs.jsonl"):
        items.append({"id": r["id"], "kind": "pairs", "fact_ids": r["fact_ids"], "text": r["text"]})
    for r in read_jsonl(out / "short_sft.jsonl"):
        for k, it in enumerate(r["items"]):
            items.append({"id": f"{r['id']}::d{k}", "kind": "short_sft", "fact_ids": [r["id"]],
                          "question": it["question"], "text": it["answer"]})
    for r in read_jsonl(out / "false_premise.jsonl"):
        if not r.get("skip"):
            items.append({"id": f"{r['id']}::e", "kind": "false_premise", "fact_ids": [r["id"]],
                          "question": r["question"], "text": r["answer"], "confuser": r.get("confuser", "")})
    return items


def verify_prompt(item: dict, normed: dict) -> str:
    src_facts = [f for i in item["fact_ids"] for f in normed[i]["atomic_facts"]]
    source = "\n".join(f"[{k}] {f}" for k, f in enumerate(src_facts, 1))
    if item["kind"] in ("rewrite", "pairs"):
        shown = f"PASSAGE:\n{item['text']}"
        note = ""
        if item.get("confusers"):
            note = (f"Saying the subject is not to be confused with {', '.join(item['confusers'])} is allowed; "
                    "any other claim about those names is unsupported. ")
    else:
        shown = f"USER QUESTION: {item['question']}\nANSWER: {item['text']}"
        note = "FAIL if the answer does not correctly answer the question. "
        if item["kind"] == "false_premise":
            note = ("The question is meant to contain a false assumption. FAIL if the assumption is in fact "
                    "true, or if the question could be answered truthfully from the facts (a real question "
                    "wrongly called a false premise). PASS only if the facts prove the assumption false and "
                    "the answer rejects it and is itself fully supported. ")
    return (
        f"SOURCE FACTS:\n{source}\n\n{shown}\n\n"
        "Go sentence by sentence and, for each, find the numbered fact that states it. Check dates, numbers, "
        "names, who did what, links between subjects and words like 'first', 'largest' or 'only'. Any sentence, "
        "clause or descriptive phrase that no fact states (for example 'a period marked by challenges', "
        f"'often includes', 'is famous for') is unsupported. {note}"
        "FAIL if anything is unsupported by or contradicts the SOURCE FACTS, even if true in reality.\n"
        'JSON: {"unsupported": ["claim", ...], "verdict": "PASS" or "FAIL"}'
    )


def stage_verify(run: Runner, facts: dict, normed: dict) -> None:
    out = run.out
    items = [i for i in collect_items(out) if all(f in normed and f in facts for f in i["fact_ids"])]
    path = out / "verify.jsonl"
    seen = {r["id"] for r in read_jsonl(path)}
    jobs, rejected = [], []
    for it in items:
        if it["id"] in seen:
            continue
        reason = string_check(it, facts, normed)
        if reason:
            rejected.append({"id": it["id"], "verdict": "FAIL", "reason": reason})
            continue
        # Mock: fail a stable 1 in 10 so dropping is exercised.
        mock = "FAIL" if int(hashlib.sha256(it["id"].encode()).hexdigest(), 16) % 10 == 0 else "PASS"
        jobs.append(job(it["id"], verify_prompt(it, normed), {"verdict": mock}))
    append_jsonl(path, rejected)
    run.run_stage("verify", jobs, LOW_TEMP, 300, parse_verdict)

    verdicts = {r["id"]: r for r in read_jsonl(path)}
    print("\nPass rates (all runs):")
    for kind in ("rewrite", "pairs", "short_sft", "false_premise"):
        ids = [i["id"] for i in items if i["kind"] == kind]
        passed = sum(verdicts.get(i, {}).get("verdict") == "PASS" for i in ids)
        reasons = Counter(verdicts[i].get("reason", "model") for i in ids
                          if verdicts.get(i, {}).get("verdict") == "FAIL")
        rate = 100 * passed / len(ids) if ids else 0.0
        print(f"  {kind:<14} {passed:>6}/{len(ids):<6} ({rate:.1f}%)  fails: {dict(reasons)}")


def item_kind(item_id: str) -> str:
    if item_id.startswith("pair::"):
        return "pairs"
    if "::d" in item_id:
        return "short_sft"
    if item_id.endswith("::e"):
        return "false_premise"
    return "rewrite"


def redo_stages(out: Path, stages: set[str]) -> None:
    """Move the named stages' outputs to *.old.jsonl and drop their verdicts, so they run again."""
    for st in sorted(stages):
        p = out / f"{st}.jsonl"
        if p.exists():
            p.replace(out / f"{st}.old.jsonl")
            print(f"[redo] {st}.jsonl -> {st}.old.jsonl")
    vp = out / "verify.jsonl"
    if vp.exists():
        rows = read_jsonl(vp)
        keep = [r for r in rows if item_kind(r["id"]) not in stages]
        vp.replace(out / "verify.old.jsonl")
        append_jsonl(vp, keep)
        print(f"[redo] verify.jsonl: kept {len(keep)}, set aside {len(rows) - len(keep)} verdicts")


# ---------------------------------------------------------------- main

def main() -> int:
    here = Path(__file__).resolve().parent
    default_facts = here.parent / "data" / "facts" / "fact_bank.jsonl"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--facts", type=Path, default=default_facts)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--backend", choices=["vllm", "mock"], default="vllm")
    ap.add_argument("--limit", type=int, default=0, help="use N facts spread across the bank")
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    ap.add_argument("--pairs", type=int, default=2000)
    ap.add_argument("--false-premise", type=int, default=450, help="attempts; some fail verification")
    ap.add_argument("--chunk", type=int, default=512, help="prompts per write to disk")
    ap.add_argument("--redo", nargs="+", default=[], choices=["rewrite", "pairs", "short_sft", "false_premise"],
                    help="set these stages' outputs and their verdicts aside (*.old.jsonl) and regenerate them")
    args = ap.parse_args()

    all_facts = read_jsonl(args.facts)
    if not all_facts:
        print(f"No facts found at {args.facts}", file=sys.stderr)
        return 1
    per_entity = Counter(f["entity"] for f in all_facts)
    single = {f["id"] for f in all_facts if per_entity[f["entity"]] == 1}
    facts, n_pairs, n_fp = all_facts, args.pairs, args.false_premise
    if 0 < args.limit < len(all_facts):
        step = len(all_facts) / args.limit
        facts = [all_facts[int(i * step)] for i in range(args.limit)]
        n_pairs = max(10, round(args.pairs * args.limit / len(all_facts)))
    by_id = {f["id"]: f for f in facts}

    args.out.mkdir(parents=True, exist_ok=True)
    backend = MockBackend() if args.backend == "mock" else VllmBackend(args.model)
    if args.redo:
        redo_stages(args.out, set(args.redo))
    run = Runner(args, backend, args.out)
    print(f"{len(facts)} facts, backend={args.backend}, out={args.out}")

    def normed():
        return {r["id"]: r for r in read_jsonl(args.out / "normalize.jsonl") if r["id"] in by_id}

    for stage in [s for s in STAGES if s in args.stages]:
        if stage == "normalize":
            stage_normalize(run, facts)
        elif stage == "rewrite":
            stage_rewrite(run, facts, normed(), single)
        elif stage == "pairs":
            stage_pairs(run, facts, normed(), n_pairs)
        elif stage == "short_sft":
            stage_short_sft(run, facts, normed())
        elif stage == "false_premise":
            stage_false_premise(run, facts, normed(), n_fp)
        else:
            stage_verify(run, by_id, normed())

    print("\nTokens generated this run:")
    for stage in STAGES:
        if stage in args.stages:
            print(f"  {stage:<14} {run.tokens[stage]:>12,}")
    print(f"  {'total':<14} {sum(run.tokens.values()):>12,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
