#!/usr/bin/env python3
"""
SRI-LANKA-GPT V6 trainer (Qwen3-1.7B and Qwen3-4B-Instruct-2507, Unsloth, closed-book QA).

Stages
  1. CPT, full fine-tuning by default (--cpt-mode full), 2 epochs over the V6 paraphrase corpus
     plus V5's CPT mix (same weights, 10% replay, packing=False so documents stay isolated).
     Runs in a child process and saves a 16-bit base to disk. Unsloth's get_peft_model has no
     effect on a full_finetuning model, so stages 2-4 reload that base and add a fresh LoRA.
     --cpt-mode lora: LoRA r=256 with embed_tokens/lm_head in modules_to_save (embedding LR 5e-6),
     merged to 16-bit and reloaded the same way.
  2. SFT, LoRA r=64 (rsLoRA scale 2.0), 2 epochs, short-answer style: V6 short + false-premise
     rows plus master rows whose answers are 50 words or fewer. Dev-80 after each epoch, top-2 soup.
  3. Gentle RPO: on-policy mining + static DPO + fact-bank hard negatives
     (confuser swap, and padding with one false extra sentence).
  4. GRPO (optional, --grpo/--no-grpo), verifiable reward with a penalty above 40 words.
  The winner is picked on dev-80 only; eval v3 is scored once, on the winner.

Live events follow docs/V6_LIVE_EVENTS.md (status, train_log, eval_item, stage_result).

  python train_colab_v6.py --model 4b                 # full run (Colab)
  python train_colab_v6.py --model 1.7b --dry-run     # data counts + fake events, no torch
  python train_colab_v6.py --model 1.7b --smoke       # ~40 rows per dataset, tiny step counts
"""

from __future__ import annotations

import argparse
import difflib
import gc
import hashlib
import inspect
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("UNSLOTH_BLOCK_CUDAGRAPHS", "0")
os.environ.setdefault("UNSLOTH_GC_KEEP_LAYERS", "0")

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
for _p in (SCRIPT_DIR, ROOT / "scripts", Path("/content")):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.append(str(_p))

from grading import score_answer, strip_think_tags  # noqa: E402  (shared grader, scripts/grading.py)

ON_COLAB = Path("/content").exists()


def _pick_data_dir() -> Path:
    if os.environ.get("SLGPT_DATA_DIR"):
        return Path(os.environ["SLGPT_DATA_DIR"])
    if Path("/content/v6_data").exists():
        return Path("/content/v6_data")
    return ROOT / "data"


DATA_DIR = _pick_data_dir()
OUT_DIR = Path(os.environ.get("SLGPT_OUT_DIR", "/content" if ON_COLAB else str(ROOT / "outputs" / "v6")))
DRIVE_ROOT = Path("/content/drive/MyDrive")
DRIVE_DIR = DRIVE_ROOT / "SRI-LANKA-GPT-V6"

MAX_SEQ_LENGTH = 1536
REPLAY_RATIO = 0.10
CPT_REPLAY_RATIO = 0.10
CPT_EPOCHS = 2
CPT_WARMUP = 0.03
SFT_EPOCHS = 2
SFT_MAX_WORDS = 50
DPO_BETA = 0.20
RPO_NLL_WEIGHT = 1.0
DPO_EPOCHS = 1
DPO_GRAD_ACCUM = 8
HARD_NEG_CAP = 300  # per hard-negative type
CHOSEN_MAX_WORDS = 40

GRPO_NUM_PROMPTS = 80
GRPO_GROUP_SIZE = 4
GRPO_GRAD_ACCUM = 4
GRPO_KL_BETA = 0.04
GRPO_MAX_NEW_TOKENS = 96
GRPO_LENGTH_LIMIT = 40

CPT_SOURCES = [  # (file under data/, weight). V5 weights; books stay at 0x.
    ("cpt/sri_lanka_corpus.jsonl", 1),
    ("cpt/sri_lanka_politics_cpt.jsonl", 4),
    ("cpt/sri_lanka_v3_multiaug_cpt.jsonl", 3),
    ("cpt/sri_lanka_wiki_expanded.jsonl", 1),
    ("cpt/sri_lanka_v6_paraphrase_cpt.jsonl", 1),  # V6: each fact already rewritten 8-10 ways
]
V6_FILES = {
    "cpt/sri_lanka_v6_paraphrase_cpt.jsonl",
    "sft/sri_lanka_v6_short_sft.jsonl",
    "sft/sri_lanka_v6_fp_sft.jsonl",
}

MODEL_CONFIGS = {
    "1.7b": {
        "tag": "1.7b",
        "base_model": "unsloth/Qwen3-1.7B",
        "lora_r": 64,
        "lora_alpha": 16,  # rsLoRA scale = 16 / sqrt(64) = 2.0 (V4 used alpha = 2r: 22.6x)
        "cpt_lora_r": 256,
        "cpt_lora_alpha": 32,  # 32 / sqrt(256) = 2.0
        "replay_ratio": 0.16,
        "l4_bs": 4,
        "l4_ga": 2,
        "cpt_full_lr": 2.0e-5,
        "cpt_lora_lr": 3.0e-5,
        "sft_lr": 6.5e-5,
        "dpo_lr": 4.0e-6,
        "grpo_lr": 2.0e-6,
        "eval_bs": 16,
        "mine_prompts": 320,
        "mine_k": 2,
    },
    "4b": {
        "tag": "4b",
        "base_model": "unsloth/Qwen3-4B-Instruct-2507",
        "lora_r": 64,
        "lora_alpha": 16,
        "cpt_lora_r": 256,
        "cpt_lora_alpha": 32,
        "replay_ratio": 0.10,
        "l4_bs": 2,
        "l4_ga": 4,
        "cpt_full_lr": 1.5e-5,
        "cpt_lora_lr": 3.0e-5,
        "sft_lr": 6.0e-5,
        "dpo_lr": 2.0e-6,
        "grpo_lr": 1.5e-6,
        "eval_bs": 8,
        "mine_prompts": 260,
        "mine_k": 1,
    },
}
EMBEDDING_LR = 5e-6

# Full-FT memory: bf16 weights + bf16 grads + 8-bit AdamW ~ 6 bytes/param; with fp32 master
# weights (float32_mixed_precision) ~ 10 bytes/param. 1.7B ~ 2.0B params, 4B ~ 4.0B params.
# Pure bf16 rounds away many updates at lr ~1e-5, so fp32 master weights are used when they fit.
# Rows: (min GiB, fp32_master, per_device_bs, grad_accum). Effective batch stays 16 sequences.
FULL_FT_PLANS = {
    "1.7b": [(75.0, True, 8, 2), (38.0, True, 4, 4), (21.0, False, 2, 8)],
    "4b": [(75.0, True, 4, 4), (38.0, False, 2, 8)],
}
MIN_FULL_FT_GB = {"1.7b": 21.0, "4b": 38.0}

SYSTEM_PROMPT = (
    "You are SRI-LANKA-GPT, a knowledgeable, accurate, and friendly expert on "
    "Sri Lanka — covering its history, geography, cuisine, culture, festivals, "
    "religions, UNESCO landmarks, wildlife, languages, society, economy, and "
    "governance. Answer clearly and directly from your knowledge without tool "
    "calling. When asked non-Sri-Lanka questions, answer helpfully and normally."
)

CONFUSER_MAP: Dict[str, List[str]] = {
    "kiribath": ["kottu", "godamba"],
    "kottu": ["kiribath"],
    "pittu": ["godamba", "kottu"],
    "lunu miris": ["kiribath kottu", "seeni sambol"],
    "seeni sambol": ["theriyal", "lunu miris"],
    "ambalangoda": ["ambalantota"],
    "martin wickramasinghe": ["shehan karunatilaka"],
    "shehan karunatilaka": ["martin wickramasinghe", "chloe"],
    "vesak": ["poson"],
    "poya": ["poson"],
    "ruwanwelisaya": ["jetavanaramaya"],
    "lovamahapaya": ["jetavanaramaya"],
    "thuparamaya": ["jetavanaramaya"],
    "yala": ["wilpattu"],
    "udawalawe": ["wilpattu"],
    "bundala": ["wilpattu", "minneriya"],
    "pigeon island": ["bundala"],
    "kumana": ["chilaw", "wilpattu"],
    "koneswaram": ["nallur"],
    "kataragama": ["nallur"],
    "dambana": ["dambulla"],
    "dambulla": ["kataragama"],
    "mahaweli": ["malvatu", "malwatu"],
    "ella": ["anuradhapura"],
    "harini amarasuriya": ["sajith premadasa"],
    "samagi jana balawegaya": ["janatha vimukthi peramuna", "jvp"],
    "vijayabahu i": ["parakramabahu i"],
    "rajasinha i": ["parakramabahu vi"],
    "2014": ["1996"],
    "susanthika jayasinghe": ["duncan white (again)"],
    "ayubowan": ["namaste"],
    "puran appu": ["keppetipola"],
    "tsunami": ["centered near nuwara eliya"],
    "pandukabhaya": ["dutugamunu"],
}

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
REJ_OPEN_RE = re.compile(
    r"^(no\b|actually\b|that is (false|incorrect)|this is (false|incorrect)|"
    r"it is (false|incorrect|not\b|a common myth)|contrary to\b)",
    re.IGNORECASE,
)
YEAR_RE = re.compile(r"\b(?:1[0-9]{3}|20[0-2][0-6]|[1-9][0-9]{2}\s*(?:BCE|BC|CE|AD))\b")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")

SPOT_CHECK_20 = [
    ("eval__ancient_medieval_history__002", ["bisokotuwa"]),
    ("eval__colonial_modern_history__004", ["roman-dutch"]),
    ("eval__culture_arts_festivals__002", ["ambalangoda"]),
    ("eval__economy_governance_symbols__002", ["ananda samarakoon"]),
    ("eval__economy_governance_symbols__003", ["ratnapura"]),
    ("eval__religions_philosophy__005", ["nallur"]),
    ("eval__wildlife_biodiversity__003", ["wilpattu"]),
    ("eval__unesco_landmarks__004", ["horton plains", "peak wilderness", "knuckles"]),
    ("eval_v2__core_factual__001", ["pandukabhaya"]),
    ("eval_v2__core_factual__002", ["dhatusena"]),
    ("eval_v2__core_factual__004", ["vijayaba kollaya"]),
    ("eval_v2__core_factual__006", ["parakramabahu vi"]),
    ("eval_v2__core_factual__007", ["lovamahapaya", "brazen palace"]),
    ("eval_v2__core_factual__009", ["culavamsa"]),
    ("eval_v2__core_factual__010", ["rajasinha i", "tikiri bandara"]),
    ("eval_v2__core_factual__035", ["december", "february"]),
    ("eval__cuisine_food__003", ["goraka"]),
    ("eval_v2__core_factual__124", ["duncan white", "susanthika"]),
    ("eval__economy_governance_symbols__004", ["volleyball"]),
    ("eval__unesco_landmarks__005", ["demodara", "ella"]),
]

ENTITY_STOPWORDS = {
    "Sri", "Lanka", "Lankan", "Lankans", "The", "This", "That", "These", "Those",
    "During", "After", "Before", "Under", "Between", "Among", "Along", "Around",
    "When", "Where", "While", "Which", "With", "From", "Into", "Also", "Both",
    "Many", "Most", "Some", "More", "First", "Second", "Third", "Major", "Known",
    "Because", "However", "Although", "King", "Queen", "Prince", "Province",
    "District", "Kingdom", "National", "Park", "Temple", "River", "Mountain",
    "Century", "Buddhist", "Hindu", "Sinhala", "Tamil", "English", "India",
    "Actually", "Contrary",
}
GENERIC_ENTITIES = {"sri lanka", "ceylon", "lanka", "sri lankan", "the island"}
NEGATION_WORDS = {"not", "never", "no", "neither", "nor", "isn't", "wasn't", "aren't", "weren't", "didn't", "doesn't", "cannot", "can't"}
LEAK_STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or", "is", "was", "were", "are",
    "which", "what", "who", "whom", "when", "where", "why", "how", "did", "does", "do", "by", "with",
    "from", "as", "that", "this", "its", "it", "be", "been", "sri", "lanka", "lankan", "name",
}

SET_FILES = {
    "dev80": "sft/sri_lanka_dev_qa.jsonl",
    "v1": "eval/sri_lanka_eval.jsonl",
    "v2": "eval/sri_lanka_eval_v2.jsonl",
    "v3": "eval/sri_lanka_eval_v3.jsonl",
}
SET_LABEL = {"dev80": "dev_v5", "v1": "eval_v1", "v2": "eval_v2", "v3": "eval_v3"}


# --------------------------------------------------------------------------------------
# Live events (docs/V6_LIVE_EVENTS.md)
# --------------------------------------------------------------------------------------
class EventLogger:
    """Appends one JSON event per line and flushes after each line. Never raises."""

    def __init__(self, path: Path, run_id: str, model_key: str):
        self.path = path
        self.run_id = run_id
        self.model_key = model_key
        self._fh = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except Exception as e:  # pragma: no cover
            print(f"[live] WARN cannot create {self.path.parent}: {e}", flush=True)
        self.seq = self._last_seq()

    def _last_seq(self) -> int:
        try:
            if not self.path.exists():
                return 0
            with self.path.open("rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 262144))
                tail = f.read().decode("utf-8", errors="ignore")
            for line in reversed(tail.splitlines()):
                try:
                    return int(json.loads(line)["seq"])
                except Exception:
                    continue
        except Exception:
            pass
        return 0

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None

    def resync(self) -> None:
        """Call after another process (the CPT child) has appended to the same file."""
        self.close()
        self.seq = max(self.seq, self._last_seq())

    def emit(self, type_: str, **fields) -> None:
        try:
            if self._fh is None:
                self._fh = self.path.open("a", encoding="utf-8")
            self.seq += 1
            ev = {
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                "run_id": self.run_id,
                "model_key": self.model_key,
                "seq": self.seq,
                "type": type_,
            }
            ev.update(fields)
            self._fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
            self._fh.flush()
        except Exception as e:  # the dashboard must never stop training
            print(f"[live] WARN event write failed: {e}", flush=True)

    def status(self, stage: str, message: str) -> None:
        self.emit("status", stage=stage, message=message)

    def train_log(self, stage: str, step: int, max_steps: int, epoch: float, loss, lr, eval_loss=None) -> None:
        fields = dict(
            stage=stage,
            step=int(step),
            max_steps=int(max_steps),
            epoch=round(float(epoch or 0.0), 4),
            loss=None if loss is None else round(float(loss), 6),
            lr=None if lr is None else float(lr),
        )
        if eval_loss is not None:
            fields["eval_loss"] = round(float(eval_loss), 6)
        self.emit("train_log", **fields)

    def eval_item(self, stage: str, set_: str, row: dict) -> None:
        self.emit(
            "eval_item",
            stage=stage,
            set=set_,
            id=row["id"],
            question=row["question"],
            answer=row["answer"],
            keyword_pass=bool(row["strict_pass"]),
            concept_rate=round(float(row["concept_rate"]), 4),
            n_words=len(row["answer"].split()),
        )

    def stage_result(self, stage: str, set_: str, s: dict, winner: Optional[bool] = None) -> None:
        fields = dict(
            stage=stage,
            set=set_,
            passed=int(s["passed"]),
            total=int(s["total"]),
            strict_pct=float(s["strict_pass_pct"]),
            concept_pct=float(s["concept_hit_pct"]),
        )
        if winner is not None:
            fields["winner"] = bool(winner)
        self.emit("stage_result", **fields)


def make_logger(model_key: str) -> EventLogger:
    run_id = os.environ.get("SLGPT_RUN_ID") or f"v6_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}"
    os.environ["SLGPT_RUN_ID"] = run_id  # inherited by the CPT child process
    if os.environ.get("SLGPT_LIVE_DIR"):
        run_dir = Path(os.environ["SLGPT_LIVE_DIR"])
    elif DRIVE_ROOT.exists():
        run_dir = DRIVE_DIR / "live" / run_id
    elif ON_COLAB:
        run_dir = Path("/content/outputs/live") / run_id
    else:
        run_dir = ROOT / "outputs" / "live" / run_id
    os.environ["SLGPT_LIVE_DIR"] = str(run_dir)
    log = EventLogger(run_dir / "events.jsonl", run_id, model_key)
    print(f"[live] events -> {log.path} (run_id={run_id})", flush=True)
    return log


def make_trainer_callback(log: EventLogger, stage: str):
    from transformers import TrainerCallback

    class LiveLogCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs or ("loss" not in logs and "eval_loss" not in logs):
                return
            log.train_log(
                stage,
                state.global_step,
                state.max_steps,
                state.epoch or 0.0,
                logs.get("loss"),
                logs.get("learning_rate"),
                logs.get("eval_loss"),
            )

    return LiveLogCallback()


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def load_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def n_words(text: str) -> int:
    return len(text.split())


def assistant_words(row: dict) -> int:
    turns = [m["content"] for m in row.get("messages", []) if m.get("role") == "assistant"]
    return max((n_words(t) for t in turns), default=0)


def load_data(args) -> dict:
    """Load every dataset. Missing V6 files are fatal unless --dry-run or --allow-missing-v6."""
    tolerate = args.dry_run or args.allow_missing_v6
    missing_v6: List[str] = []

    def get(rel: str, required: bool = True) -> List[dict]:
        p = DATA_DIR / rel
        if p.exists():
            return load_jsonl(p)
        if rel in V6_FILES and tolerate:
            missing_v6.append(rel)
            print(f"[WARN] V6 file missing, continuing without it: {p} (run scripts/assemble_v6_data.py)", flush=True)
            return []
        if rel in V6_FILES:
            raise SystemExit(
                f"V6 data file missing: {p}\nRun scripts/assemble_v6_data.py first "
                f"(or pass --allow-missing-v6 for a test run)."
            )
        if required:
            raise FileNotFoundError(f"Required dataset missing: {p}")
        return []

    cap = 40 if args.smoke else None

    def smoke(rows: List[dict]) -> List[dict]:
        if cap is None or len(rows) <= cap:
            return rows
        return random.Random(7).sample(rows, cap)

    d: dict = {"missing_v6": missing_v6}
    d["cpt"] = [(rel, w, smoke(get(rel))) for rel, w in CPT_SOURCES]
    master = get("sft/sri_lanka_sft_master.jsonl")
    d["master_all"] = master
    d["master_short"] = smoke([r for r in master if assistant_words(r) <= SFT_MAX_WORDS])
    d["master_long_dropped"] = sum(1 for r in master if assistant_words(r) > SFT_MAX_WORDS)
    d["v6_short"] = smoke(get("sft/sri_lanka_v6_short_sft.jsonl"))
    d["v6_fp"] = smoke(get("sft/sri_lanka_v6_fp_sft.jsonl"))
    d["val"] = smoke([r for r in get("sft/sri_lanka_sft_val.jsonl") if assistant_words(r) <= SFT_MAX_WORDS])
    d["dpo_static"] = smoke(get("sft/sri_lanka_dpo.jsonl"))
    d["facts"] = get("facts/fact_bank.jsonl")
    d["sets"] = {}
    for s, rel in SET_FILES.items():
        rows = []
        for r in get(rel):
            rr = dict(r)
            rr["_set"] = s
            rr["eval_set"] = SET_LABEL[s]
            rr.setdefault("category", "v1_core" if s == "v1" else ("dev_factual" if s == "dev80" else "core_factual"))
            rows.append(rr)
        d["sets"][s] = smoke(rows)
    all_q = [r["question"] for rows in d["sets"].values() for r in rows]
    if args.smoke:  # the leak filter must see the full sets, not the smoke subset
        all_q = [r["question"] for rel in SET_FILES.values() for r in get(rel)]
    d["leak"] = LeakFilter(all_q)
    d["hard_neg"] = build_fact_hard_negatives(
        d["facts"], d["leak"], cap=(40 if args.smoke else HARD_NEG_CAP), seed=2027
    )
    return d


class LeakFilter:
    """Same rules as build_master_sft.is_leaked: exact, Jaccard >= 0.65, or difflib >= 0.8."""

    def __init__(self, questions: List[str]):
        self.norm_set = {self.norm(q) for q in questions if q}
        self.norms = sorted(self.norm_set)
        self.tokens = [self.toks(q) for q in questions]
        self.by_len: Dict[int, List[str]] = {}

    @staticmethod
    def norm(text: str) -> str:
        text = re.sub(r"[^a-z0-9\s]", "", text.lower().strip())
        return re.sub(r"\s+", " ", text)

    def toks(self, text: str) -> set:
        return {t for t in self.norm(text).split() if len(t) >= 2 and t not in LEAK_STOPWORDS}

    def leaked(self, q: str) -> bool:
        nq = self.norm(q)
        if not nq or nq in self.norm_set:
            return True
        tq = self.toks(q)
        if len(tq) >= 3:
            for et in self.tokens:
                if len(et) >= 3 and len(tq & et) / len(tq | et) >= 0.65:
                    return True
        ln = len(nq)
        if ln not in self.by_len:
            self.by_len[ln] = [n for n in self.norms if 2 * min(len(n), ln) >= 0.8 * (len(n) + ln)]
        for en in self.by_len[ln]:
            sm = difflib.SequenceMatcher(None, nq, en)
            if sm.real_quick_ratio() >= 0.8 and sm.quick_ratio() >= 0.8 and sm.ratio() >= 0.8:
                return True
        return False


_ABBREV = {"st", "dr", "mr", "mrs", "ms", "sir", "no", "vs", "c", "ca", "approx", "est", "jr", "sr", "gen", "lt", "col", "rev", "mt"}


def split_sentences(text: str) -> List[str]:
    """Sentence split that keeps initials ("S. W. R. D.") and short abbreviations intact."""
    text = text.strip()
    out, start = [], 0
    for m in SENT_SPLIT_RE.finditer(text):
        prev = text[start : m.start()].rstrip()
        last = re.findall(r"([A-Za-z]+)\.$", prev)
        if last and (len(last[0]) == 1 or last[0].lower() in _ABBREV):
            continue
        out.append(text[start : m.start()].strip())
        start = m.end()
    out.append(text[start:].strip())
    return [s for s in out if s]


def first_sentence(text: str) -> str:
    parts = split_sentences(text)
    return parts[0] if parts else ""


def _entity_re(name: str) -> re.Pattern:
    return re.compile(r"(?<![\w])" + re.escape(name) + r"(?![\w])", re.IGNORECASE)


def _specific_tokens(text: str) -> List[str]:
    nums = re.findall(r"\b\d{2,4}\b", text)
    caps = [w for w in re.findall(r"\b[A-Z][a-zA-Z-]{3,}\b", text) if w not in ENTITY_STOPWORDS]
    return nums + caps


def build_fact_hard_negatives(facts: List[dict], leak: LeakFilter, cap: int, seed: int) -> dict:
    """Two RPO hard-negative types from the fact bank confusers (pure Python).

    (a) confuser_swap: chosen = short correct answer; rejected = the same answer with the entity
        replaced by a look-alike confuser.
    (b) padding: chosen = short correct answer; rejected = chosen + one false extra sentence, an
        attribute lifted from a confuser's fact with the confuser's name replaced by the entity.
        The extra sentence must carry a number or name that appears nowhere in the entity's own
        facts, so it is very likely false.
    """
    by_entity: Dict[str, List[dict]] = defaultdict(list)
    for f in facts:
        by_entity[f["entity"].strip().lower()].append(f)
    entity_text = {e: " ".join(x["answer"] for x in fs).lower() for e, fs in by_entity.items()}

    rng = random.Random(seed)
    order = list(facts)
    rng.shuffle(order)
    swap_pri, swap_rest, pad_rows = [], [], []
    stats = defaultdict(int)
    for f in order:
        ent = f["entity"].strip()
        conf = [c.strip() for c in f.get("confusers", []) if c and c.strip()]
        if not conf or len(ent) < 3:
            stats["no_confusers"] += 1
            continue
        if ent.lower() in GENERIC_ENTITIES:
            stats["generic_entity"] += 1
            continue
        q = f["question"].strip()
        chosen = first_sentence(f["answer"])
        if not chosen or n_words(chosen) > CHOSEN_MAX_WORDS:
            stats["answer_too_long"] += 1
            continue
        if leak.leaked(q):
            stats["leak_dropped"] += 1
            continue
        ent_l = ent.lower()
        usable = [c for c in conf if c.lower() not in ent_l and ent_l not in c.lower()]
        if any(c.lower() in chosen.lower() for c in usable):  # answer already names a look-alike
            stats["confuser_in_answer"] += 1
            continue
        rng.shuffle(usable)
        base = {"pillar": f["pillar"], "system": SYSTEM_PROMPT, "prompt": q, "chosen": chosen}

        ent_re = _entity_re(ent)
        if not ent_re.search(chosen):
            stats["entity_not_in_answer"] += 1
            continue

        # (a) confuser swap
        for c in usable:
            if c.lower() in q.lower():
                continue
            row = dict(base, id=f"v6_swap__{f['id']}", source="fact_confuser_swap", rejected=ent_re.sub(c, chosen))
            (swap_pri if ent_l not in q.lower() else swap_rest).append(row)
            break

        # (b) padding with one false extra sentence
        own = entity_text.get(ent_l, "")
        for c in usable:
            extra = None
            for cf in by_entity.get(c.lower(), []):
                c_re = _entity_re(c)
                for sent in split_sentences(cf["answer"]):
                    m_c = c_re.search(sent)
                    # The sentence must be a claim about the confuser (named in its first 6 words).
                    if not m_c or n_words(sent[: m_c.start()]) > 5 or ent_l in sent.lower() or not (6 <= n_words(sent) <= 30):
                        continue
                    if set(re.findall(r"[a-z']+", sent.lower())) & NEGATION_WORDS:
                        continue
                    swapped = c_re.sub(ent, sent).strip()
                    novel = [t for t in _specific_tokens(swapped) if t.lower() not in own and t.lower() != ent_l]
                    if novel and swapped.lower() not in chosen.lower():
                        extra = swapped
                        break
                if extra:
                    break
            if extra:
                if extra[-1] not in ".!?":
                    extra += "."
                pad_rows.append(dict(base, id=f"v6_pad__{f['id']}", source="fact_padding", rejected=f"{chosen} {extra}"))
                break

    swaps = (swap_pri + swap_rest)[:cap]
    pads = pad_rows[:cap]
    stats["swap_candidates"] = len(swap_pri) + len(swap_rest)
    stats["swap_entity_not_in_question"] = len(swap_pri)
    stats["pad_candidates"] = len(pad_rows)
    return {"confuser_swap": swaps, "padding": pads, "stats": dict(stats)}


def plan_cpt(tag: str, mode: str, vram_gb: float, bf16_ok: bool, precision: str) -> dict:
    """Batch/precision plan for Stage 1, or SystemExit with a clear message if the GPU is too small."""
    if mode == "lora":
        load_4bit = vram_gb < 20.0
        cfg = MODEL_CONFIGS[tag]
        bs, ga = (cfg["l4_bs"], cfg["l4_ga"]) if not load_4bit else (1, 8)
        if vram_gb >= 35.0:
            bs, ga = bs * 2, max(1, ga // 2)
        return {"mode": "lora", "load_4bit": load_4bit, "fp32_master": False, "bs": bs, "ga": ga}
    if not bf16_ok or vram_gb < MIN_FULL_FT_GB[tag]:
        need = "an A100 40 GB (80 GB recommended)" if tag == "4b" else "an L4 24 GB or an A100"
        raise SystemExit(
            f"\nGPU too small for full fine-tuning of Qwen3-{tag}: {vram_gb:.1f} GiB, bf16={'yes' if bf16_ok else 'no'}.\n"
            f"Full-FT CPT needs {need} with bfloat16.\n"
            f"Switch the Colab runtime, or rerun with --cpt-mode lora (LoRA r=256 CPT fits smaller GPUs).\n"
        )
    for min_gb, fp32_master, bs, ga in FULL_FT_PLANS[tag]:
        if vram_gb >= min_gb:
            break
    if precision == "bf16":
        fp32_master = False
    elif precision == "fp32":
        if not fp32_master and vram_gb < (75.0 if tag == "4b" else 38.0):
            raise SystemExit(f"--cpt-precision fp32 needs more memory than {vram_gb:.1f} GiB for Qwen3-{tag}.")
        fp32_master = True
    return {"mode": "full", "load_4bit": False, "fp32_master": fp32_master, "bs": bs, "ga": ga}


def gpu_info() -> Tuple[str, float, bool]:
    """(name, GiB, bf16) from nvidia-smi, without creating a CUDA context in this process."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout.strip().splitlines()[0]
        name, mem_mib, cap = [x.strip() for x in out.split(",")[:3]]
        return name, float(mem_mib) / 1024.0, float(cap) >= 8.0
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return props.name, props.total_memory / (1024 ** 3), torch.cuda.is_bf16_supported()
    except Exception:
        pass
    raise SystemExit("No CUDA GPU found. Use a Colab GPU runtime (or --dry-run for a data check).")


def est_tokens(texts_chars: int) -> int:
    return texts_chars // 4


# --------------------------------------------------------------------------------------
# Rewards and mining helpers (from V5)
# --------------------------------------------------------------------------------------
def _extract_gold_anchors(gold_ans: str) -> Tuple[bool, List[str], List[str]]:
    low = gold_ans.strip().lower()
    needs_refute = (
        low.startswith("no.") or low.startswith("no,") or low.startswith("actually,") or low.startswith("it is not")
    )
    years = [y.replace(" ", "").lower() for y in YEAR_RE.findall(gold_ans)]
    caps = re.findall(r"\b[A-Z][a-zA-Z-]{4,}\b", gold_ans)
    ents, seen = [], set()
    for w in caps:
        if w in ENTITY_STOPWORDS:
            continue
        wl = w.lower()
        if wl not in seen:
            seen.add(wl)
            ents.append(wl)
    return needs_refute, list(dict.fromkeys(years)), ents[:6]


def _triggered_confusers(prompt: str, gold_ans: str, cand: str) -> List[str]:
    p_l, g_l, c_l = prompt.lower(), gold_ans.lower(), cand.lower()
    hits = []
    for target, lures in CONFUSER_MAP.items():
        if target in g_l and target not in p_l:
            for lure in lures:
                if lure in c_l and lure not in g_l and lure not in p_l:
                    hits.append(lure)
    return hits


def compute_verifiable_reward(prompt: str, gold_ans: str, cand: str) -> float:
    """Deterministic reward in roughly [-1.8, +1.5]. V6: short answers are fine, >40 words is penalised."""
    cand = cand.strip()
    words = cand.split()
    if len(words) < 3:
        return -1.0
    needs_refute, years, ents = _extract_gold_anchors(gold_ans)
    c_l = cand.lower()
    c_compact = c_l.replace(" ", "")
    anchors = years + ents
    recall = (sum(1 for a in anchors if a in c_compact or a in c_l) / float(len(anchors))) if anchors else 0.5
    reward = 1.0 * recall

    first_sent = re.split(r"(?<=[.!?])\s+", cand, maxsplit=1)[0].lower()
    refuted = bool(REJ_OPEN_RE.search(cand)) or any(
        tok in first_sent for tok in ("is not ", "was not ", "are not ", "did not ", "actually ", "never ")
    )
    if needs_refute:
        reward += 0.5 if refuted else -0.8
    if CJK_RE.search(cand):
        reward -= 0.8
    if _triggered_confusers(prompt, gold_ans, cand):
        reward -= 0.6
    # V6 length penalty: padding past 40 words is where false extra claims appear.
    if len(words) > GRPO_LENGTH_LIMIT:
        reward -= min(0.8, 0.3 + 0.01 * (len(words) - GRPO_LENGTH_LIMIT))
    return round(reward, 4)


def single_turn_pairs(rows: List[dict], min_w: int, max_w: int) -> List[Tuple[dict, str, str]]:
    out = []
    for r in rows:
        if r.get("priority") not in ("gold", "v6_short", "v6_fp"):
            continue
        msgs = r.get("messages", [])
        u = [m for m in msgs if m.get("role") == "user"]
        a = [m for m in msgs if m.get("role") == "assistant"]
        if len(u) == 1 and len(a) == 1:
            ans = a[0]["content"].strip()
            if min_w <= n_words(ans) <= max_w:
                out.append((r, u[0]["content"].strip(), ans))
    return out


# --------------------------------------------------------------------------------------
# Torch helpers
# --------------------------------------------------------------------------------------
def format_generation_prompt(tokenizer, msgs: List[dict]) -> str:
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def build_sft_config(cls, base_kwargs: dict):
    valid = set(inspect.signature(cls.__init__).parameters.keys())
    cfg = dict(base_kwargs)
    if "max_seq_length" in valid:
        cfg["max_seq_length"] = MAX_SEQ_LENGTH
    elif "max_length" in valid:
        cfg["max_length"] = MAX_SEQ_LENGTH
    if "dataset_text_field" in valid:
        cfg["dataset_text_field"] = "text"
    if "dataset_num_proc" in valid:
        cfg["dataset_num_proc"] = 2
    if "packing" in valid:
        cfg["packing"] = False
    if "eval_strategy" in cfg and "eval_strategy" not in valid and "evaluation_strategy" in valid:
        cfg["evaluation_strategy"] = cfg.pop("eval_strategy")
    return cls(**{k: v for k, v in cfg.items() if k in valid})


def build_sft_trainer(trainer_cls, model, tokenizer, train_dataset, eval_dataset, args):
    valid = set(inspect.signature(trainer_cls.__init__).parameters.keys())
    kw = dict(model=model, train_dataset=train_dataset, args=args)
    if eval_dataset is not None and "eval_dataset" in valid:
        kw["eval_dataset"] = eval_dataset
    if "processing_class" in valid:
        kw["processing_class"] = tokenizer
    elif "tokenizer" in valid:
        kw["tokenizer"] = tokenizer
    if "dataset_text_field" in valid:
        kw["dataset_text_field"] = "text"
    if "max_seq_length" in valid:
        kw["max_seq_length"] = MAX_SEQ_LENGTH
    if "dataset_num_proc" in valid:
        kw["dataset_num_proc"] = 2
    if "packing" in valid:
        kw["packing"] = False
    return trainer_cls(**kw)


def get_stop_ids(tokenizer) -> List[int]:
    stop_ids = []
    if tokenizer.eos_token_id is not None:
        stop_ids.append(tokenizer.eos_token_id)
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end != tokenizer.unk_token_id and im_end not in stop_ids:
        stop_ids.append(im_end)
    return stop_ids


def snapshot_lora(model) -> Dict[str, object]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def restore_lora(model, state: Dict[str, object]) -> None:
    import torch

    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in state:
                p.copy_(state[n].to(device=p.device, dtype=p.dtype))


def summarize_rows(subset: List[dict]) -> dict:
    tot = len(subset)
    ok = sum(1 for r in subset if r["strict_pass"])
    c_sum = sum(r["concept_rate"] for r in subset)
    return {
        "passed": ok,
        "total": tot,
        "strict_pass_pct": round(ok / max(1, tot) * 100.0, 2),
        "concept_hit_pct": round(c_sum / max(1, tot) * 100.0, 2),
        "mean_words": round(sum(n_words(r["answer"]) for r in subset) / max(1, tot), 1),
    }


def build_eval_summary(details: List[dict], label: str, elapsed: float) -> dict:
    by_set, by_cat, by_pillar = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in details:
        by_set[r["set"]].append(r)
        by_cat[r["category"]].append(r)
        by_pillar[r["pillar"]].append(r)
    by_id = {r["id"]: r for r in details}
    cjk_hits = [r["id"] for r in details if CJK_RE.search(r["answer"])]
    fps = [r for r in details if "false_premise" in r["category"]]
    fp_no = sum(1 for r in fps if REJ_OPEN_RE.search(r["answer"].strip()))
    fp_both = sum(1 for r in fps if r["strict_pass"] and REJ_OPEN_RE.search(r["answer"].strip()))
    spot_hits = spot_avail = 0
    for qid, reqs in SPOT_CHECK_20:
        if qid in by_id:
            spot_avail += 1
            if all(req in by_id[qid]["answer"].lower() for req in reqs):
                spot_hits += 1
    return {
        "label": label,
        "elapsed_sec": round(elapsed, 1),
        "combined": summarize_rows(details),
        "by_set": {k: summarize_rows(v) for k, v in sorted(by_set.items())},
        "by_category": {k: summarize_rows(v) for k, v in sorted(by_cat.items())},
        "by_pillar": {k: summarize_rows(v) for k, v in sorted(by_pillar.items())},
        "audit": {
            "cjk_drift_count": len(cjk_hits),
            "cjk_drift_ids": cjk_hits,
            "false_premise_explicit_no_count": fp_no,
            "false_premise_explicit_no_pct": round(fp_no / max(1, len(fps)) * 100.0, 1),
            "false_premise_both_count": fp_both,
            "exact_entity_spot_check_hits": spot_hits,
            "exact_entity_spot_check_total": spot_avail,
            "share_over_40_words_pct": round(
                100.0 * sum(1 for r in details if n_words(r["answer"]) > 40) / max(1, len(details)), 1
            ),
        },
    }


def detail_row(it: dict, ans: str) -> dict:
    sc = score_answer(it, ans)
    return {
        "id": it["id"],
        "set": it["_set"],
        "eval_set": it.get("eval_set"),
        "pillar": it.get("pillar", "unknown"),
        "category": it.get("category", "core"),
        "question": it["question"],
        "answer": ans,
        "reference_answer": it.get("reference_answer", ""),
        "n_words": n_words(ans),
        **sc,
    }


def run_batched_eval(
    model,
    tokenizer,
    items: List[dict],
    label: str,
    stage: str,
    log: Optional[EventLogger],
    max_new_tokens: int = 192,
    batch_size: int = 16,
) -> Tuple[dict, List[dict]]:
    """Greedy eval. Emits one eval_item per answer as it is generated, then a stage_result per set."""
    from unsloth import FastLanguageModel
    import torch

    FastLanguageModel.for_inference(model)
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    stop_ids = get_stop_ids(tokenizer)
    prompts = [
        format_generation_prompt(tokenizer, [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": it["question"]}])
        for it in items
    ]
    lengths = [len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    order = sorted(range(len(items)), key=lambda i: lengths[i])
    rows_by_idx: Dict[int, dict] = {}
    t0 = time.perf_counter()
    pos, cur_bs = 0, batch_size
    with torch.inference_mode():
        while pos < len(items):
            chunk = order[pos : pos + cur_bs]
            try:
                inputs = tokenizer([prompts[i] for i in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                in_len = inputs["input_ids"].shape[1]
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.05,
                    eos_token_id=stop_ids or tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )
                for row_i, orig_i in enumerate(chunk):
                    ans = strip_think_tags(tokenizer.decode(out[row_i][in_len:], skip_special_tokens=True))
                    row = detail_row(items[orig_i], ans)
                    rows_by_idx[orig_i] = row
                    if log is not None:
                        log.eval_item(stage, row["set"], row)
                del inputs, out
                pos += len(chunk)
                if len(items) > 100 and (pos % 64 == 0 or pos >= len(items)):
                    print(f"  [{label}] {pos:>3}/{len(items)} evaluated ({time.perf_counter() - t0:.1f}s)", flush=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                gc.collect()
                if cur_bs <= 1:
                    raise
                cur_bs = max(1, cur_bs // 2)
                print(f"  [WARN] OOM during eval — reducing bs to {cur_bs}", flush=True)
    tokenizer.padding_side = orig_side

    details = [rows_by_idx[i] for i in range(len(items))]
    summary = build_eval_summary(details, label, time.perf_counter() - t0)
    if log is not None:
        for s, sm in summary["by_set"].items():
            log.stage_result(stage, s, sm)
    c, a = summary["combined"], summary["audit"]
    print(
        f"  [{label}] {c['passed']}/{c['total']} ({c['strict_pass_pct']:.1f}% strict, {c['concept_hit_pct']:.1f}% concept, "
        f"{c['mean_words']} words avg, {a['share_over_40_words_pct']}% >40w) | CJK={a['cjk_drift_count']} | "
        f"FP_no={a['false_premise_explicit_no_count']} ({summary['elapsed_sec']}s)",
        flush=True,
    )
    if len(summary["by_set"]) > 1:
        for k, s in summary["by_set"].items():
            print(f"    {k:<6}: {s['passed']:>3}/{s['total']:<3} ({s['strict_pass_pct']:>5.1f}% strict)", flush=True)
    return summary, details


def mine_on_policy_facttune_pairs(model, tokenizer, pool_rows: List[dict], max_prompts: int, k_rollouts: int) -> List[dict]:
    """V5 confuser-aware on-policy mining, restricted to short gold answers, plus a padding check."""
    from unsloth import FastLanguageModel
    import torch

    gold_single = single_turn_pairs(pool_rows, 3, SFT_MAX_WORDS)

    def priority_score(item) -> int:
        _, u, a = item
        needs_refute, years, ents = _extract_gold_anchors(a)
        has_confuser = any(t in a.lower() and t not in u.lower() for t in CONFUSER_MAP)
        return (4 if needs_refute else 0) + (3 if has_confuser else 0) + (2 if years else 0) + (1 if len(ents) >= 2 else 0)

    rng = random.Random(202650)
    rng.shuffle(gold_single)
    gold_single.sort(key=priority_score, reverse=True)
    selected = gold_single[:max_prompts]
    print(f"\n=== [Stage 3a] On-policy mining ({len(selected)} prompts x K={k_rollouts}) ===", flush=True)
    FastLanguageModel.for_inference(model)
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    stop_ids = get_stop_ids(tokenizer)
    prompts = [
        format_generation_prompt(tokenizer, [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": u}])
        for _, u, _ in selected
    ]
    mined: List[dict] = []
    t0 = time.perf_counter()
    bs, pos = 8, 0
    while pos < len(selected):
        chunk_sel = selected[pos : pos + bs]
        chunk_p = prompts[pos : pos + bs]
        try:
            with torch.inference_mode():
                inputs = tokenizer(chunk_p, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                in_len = inputs["input_ids"].shape[1]
                out = model.generate(
                    **inputs,
                    max_new_tokens=110,
                    do_sample=True,
                    temperature=0.75,
                    top_p=0.90,
                    num_return_sequences=k_rollouts,
                    eos_token_id=stop_ids or tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for row_i, (r, u, gold_ans) in enumerate(chunk_sel):
                needs_refute, years, ents = _extract_gold_anchors(gold_ans)
                best_neg: Optional[Tuple[float, str]] = None
                for k_i in range(k_rollouts):
                    cand = strip_think_tags(tokenizer.decode(out[row_i * k_rollouts + k_i][in_len:], skip_special_tokens=True))
                    if n_words(cand) < 3 or cand.lower() == gold_ans.lower():
                        continue
                    cand_l = cand.lower()
                    first_s = re.split(r"(?<=[.!?])\s+", cand, maxsplit=1)[0].lower()
                    missed_refute = needs_refute and not (
                        REJ_OPEN_RE.search(cand.strip())
                        or any(tok in first_s for tok in ("is not ", "was not ", "are not ", "did not ", "actually ", "never "))
                    )
                    missed_year = any(y not in cand_l.replace(" ", "") for y in years)
                    ent_hit = (sum(1 for e in ents if e in cand_l) / len(ents)) if ents else 1.0
                    padded = n_words(cand) > max(CHOSEN_MAX_WORDS, 2 * n_words(gold_ans))
                    if CJK_RE.search(cand) or missed_refute or missed_year or ent_hit < 0.65 or _triggered_confusers(u, gold_ans, cand) or padded:
                        rew = compute_verifiable_reward(u, gold_ans, cand)
                        if best_neg is None or rew < best_neg[0]:
                            best_neg = (rew, cand)
                if best_neg is not None:
                    mined.append({
                        "id": f"onpolicy_v6__{r['id']}",
                        "pillar": r.get("pillar", "unknown"),
                        "source": "on_policy_facttune_v6",
                        "system": SYSTEM_PROMPT,
                        "prompt": u,
                        "chosen": gold_ans,
                        "rejected": best_neg[1],
                    })
            del inputs, out
            pos += len(chunk_sel)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            gc.collect()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
    tokenizer.padding_side = orig_side
    gc.collect()
    torch.cuda.empty_cache()
    print(f"On-policy mining: {len(mined)} pairs in {time.perf_counter() - t0:.1f}s.", flush=True)
    return mined


def compute_response_mean_logp(model, input_ids, prompt_len: int):
    labels = input_ids.clone()
    labels[:, :prompt_len] = -100
    out = model(input_ids=input_ids, labels=labels)
    return -out.loss, out.loss


def run_stage3_gentle_rpo(model, tokenizer, dpo_rows: List[dict], dpo_lr: float, log: EventLogger) -> dict:
    import bitsandbytes as bnb
    import torch
    import torch.nn.functional as F
    from unsloth import FastLanguageModel

    print(f"\n=== [Stage 3b] Gentle RPO ({len(dpo_rows)} pairs, beta={DPO_BETA}, nll_w={RPO_NLL_WEIGHT}, lr={dpo_lr}) ===", flush=True)
    encoded = []
    for row in dpo_rows:
        prompt_txt = format_generation_prompt(
            tokenizer, [{"role": "system", "content": row.get("system", SYSTEM_PROMPT)}, {"role": "user", "content": row["prompt"]}]
        )
        p_ids = tokenizer(prompt_txt, add_special_tokens=False)["input_ids"]
        c_ids = tokenizer(row["chosen"].strip() + "<|im_end|>", add_special_tokens=False)["input_ids"]
        r_ids = tokenizer(row["rejected"].strip() + "<|im_end|>", add_special_tokens=False)["input_ids"]
        if not c_ids or not r_ids or len(p_ids) + max(len(c_ids), len(r_ids)) > 1024:
            continue
        encoded.append({"prompt_len": len(p_ids), "chosen_ids": p_ids + c_ids, "rejected_ids": p_ids + r_ids})
    print(f"Tokenized {len(encoded)} RPO pairs. Precomputing reference log-probs...", flush=True)
    model.eval()
    with torch.no_grad():
        for item in encoded:
            c_t = torch.tensor([item["chosen_ids"]], dtype=torch.long, device="cuda")
            r_t = torch.tensor([item["rejected_ids"]], dtype=torch.long, device="cuda")
            item["ref_chosen_logp"] = float(compute_response_mean_logp(model, c_t, item["prompt_len"])[0].item())
            item["ref_rejected_logp"] = float(compute_response_mean_logp(model, r_t, item["prompt_len"])[0].item())

    FastLanguageModel.for_training(model)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.AdamW8bit(trainable, lr=dpo_lr, weight_decay=0.01)
    total_opt_steps = math.ceil(len(encoded) / DPO_GRAD_ACCUM) * DPO_EPOCHS
    warmup_steps = max(2, int(total_opt_steps * 0.15))

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return dpo_lr * float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return dpo_lr * max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    rng = random.Random(202650)
    global_step = 0
    last = {}
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, DPO_EPOCHS + 1):
        rng.shuffle(encoded)
        acc_dpo = acc_nll = acc_margin = acc_pref = 0.0
        micro = 0
        for idx, item in enumerate(encoded, start=1):
            c_t = torch.tensor([item["chosen_ids"]], dtype=torch.long, device="cuda")
            r_t = torch.tensor([item["rejected_ids"]], dtype=torch.long, device="cuda")
            pi_c, c_nll = compute_response_mean_logp(model, c_t, item["prompt_len"])
            pi_r, _ = compute_response_mean_logp(model, r_t, item["prompt_len"])
            margin = DPO_BETA * (pi_c - item["ref_chosen_logp"]) - DPO_BETA * (pi_r - item["ref_rejected_logp"])
            dpo_loss = -F.logsigmoid(margin)
            ((dpo_loss + RPO_NLL_WEIGHT * c_nll) / DPO_GRAD_ACCUM).backward()
            acc_dpo += float(dpo_loss.detach().item())
            acc_nll += float(c_nll.detach().item())
            acc_margin += float(margin.detach().item())
            acc_pref += 1.0 if float(margin.detach().item()) > 0.0 else 0.0
            micro += 1
            if idx % DPO_GRAD_ACCUM == 0 or idx == len(encoded):
                cur_lr = get_lr(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step == 1 or global_step % 10 == 0 or global_step == total_opt_steps:
                    last = {"dpo_loss": acc_dpo / micro, "nll": acc_nll / micro, "margin": acc_margin / micro, "pair_acc": acc_pref / micro}
                    print(
                        f"  RPO Step {global_step:>3}/{total_opt_steps} | dpo_loss={last['dpo_loss']:.4f} | nll={last['nll']:.4f} | "
                        f"margin={last['margin']:+.4f} | pair_acc={last['pair_acc'] * 100:.1f}% | lr={cur_lr:.2e}",
                        flush=True,
                    )
                    log.train_log("rpo", global_step, total_opt_steps, global_step / max(1, total_opt_steps), last["dpo_loss"] + RPO_NLL_WEIGHT * last["nll"], cur_lr)
                    acc_dpo = acc_nll = acc_margin = acc_pref = 0.0
                    micro = 0
    return {"pairs": len(encoded), "opt_steps": global_step, "last": last}


def run_stage4_verifiable_grpo(model, tokenizer, pool_rows: List[dict], grpo_lr: float, log: EventLogger, num_prompts: int, group_size: int = GRPO_GROUP_SIZE) -> dict:
    import bitsandbytes as bnb
    import torch
    from unsloth import FastLanguageModel

    refute_pool, confuser_pool = [], []
    for _, u, a in single_turn_pairs(pool_rows, 3, 60):
        if _extract_gold_anchors(a)[0]:
            refute_pool.append((u, a))
        elif any(t in a.lower() and t not in u.lower() for t in CONFUSER_MAP):
            confuser_pool.append((u, a))
    rng = random.Random(202655)
    rng.shuffle(refute_pool)
    rng.shuffle(confuser_pool)
    half = num_prompts // 2
    selected = refute_pool[:half] + confuser_pool[: num_prompts - min(half, len(refute_pool))]
    rng.shuffle(selected)
    print(f"\n=== [Stage 4] Verifiable-reward GRPO ({len(selected)} prompts x G={group_size}, kl={GRPO_KL_BETA}, lr={grpo_lr}) ===", flush=True)
    if not selected:
        return {"prompts": 0, "opt_steps": 0, "skipped_tied": 0, "mean_reward": 0.0}

    ref_state = snapshot_lora(model)
    FastLanguageModel.for_training(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.AdamW8bit(trainable, lr=grpo_lr, weight_decay=0.01)
    stop_ids = get_stop_ids(tokenizer)
    total_opt_steps = max(1, math.ceil(len(selected) / GRPO_GRAD_ACCUM))
    opt_step = skipped_tied = 0
    reward_hist: List[float] = []
    t0 = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    for p_idx, (u, gold_ans) in enumerate(selected, start=1):
        prompt_txt = format_generation_prompt(tokenizer, [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": u}])
        p_ids = tokenizer(prompt_txt, add_special_tokens=False)["input_ids"]
        FastLanguageModel.for_inference(model)
        orig_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        with torch.inference_mode():
            inp = tokenizer([prompt_txt], return_tensors="pt", add_special_tokens=False).to("cuda")
            in_len = inp["input_ids"].shape[1]
            out = model.generate(
                **inp,
                max_new_tokens=GRPO_MAX_NEW_TOKENS,
                do_sample=True,
                temperature=0.80,
                top_p=0.92,
                num_return_sequences=group_size,
                eos_token_id=stop_ids or tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        tokenizer.padding_side = orig_side
        rewards, seq_list = [], []
        for g_i in range(group_size):
            raw = out[g_i][in_len:].tolist()
            end_i = len(raw)
            for k, tid in enumerate(raw):
                if tid in stop_ids:
                    end_i = k + 1
                    break
            c_toks = raw[:end_i] or [tokenizer.eos_token_id]
            txt = strip_think_tags(tokenizer.decode(c_toks, skip_special_tokens=True))
            seq_list.append(p_ids + c_toks)
            rewards.append(compute_verifiable_reward(u, gold_ans, txt))
        del inp, out
        mean_r = sum(rewards) / len(rewards)
        std_r = math.sqrt(sum((x - mean_r) ** 2 for x in rewards) / len(rewards))
        reward_hist.append(mean_r)
        if std_r < 1e-4:
            skipped_tied += 1
        else:
            advantages = [(x - mean_r) / (std_r + 1e-5) for x in rewards]
            cur_state = snapshot_lora(model)
            restore_lora(model, ref_state)
            model.eval()
            ref_logps = []
            with torch.no_grad():
                for s_ids in seq_list:
                    t = torch.tensor([s_ids], dtype=torch.long, device="cuda")
                    ref_logps.append(float(compute_response_mean_logp(model, t, len(p_ids))[0].item()))
            restore_lora(model, cur_state)
            FastLanguageModel.for_training(model)
            model.train()
            for g_i, s_ids in enumerate(seq_list):
                t = torch.tensor([s_ids], dtype=torch.long, device="cuda")
                pi_lp, _ = compute_response_mean_logp(model, t, len(p_ids))
                kl_pen = GRPO_KL_BETA * (pi_lp - ref_logps[g_i]) ** 2
                (-(advantages[g_i] * pi_lp - kl_pen) / (group_size * GRPO_GRAD_ACCUM)).backward()
        if p_idx % GRPO_GRAD_ACCUM == 0 or p_idx == len(selected):
            prog = float(opt_step) / float(max(1, total_opt_steps))
            cur_lr = grpo_lr * max(0.10, 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            recent_r = sum(reward_hist[-8:]) / max(1, len(reward_hist[-8:]))
            if opt_step == 1 or opt_step % 5 == 0 or p_idx == len(selected):
                print(f"  GRPO Step {opt_step:>2}/{total_opt_steps} | recent_reward={recent_r:+.3f} | tied={skipped_tied} | lr={cur_lr:.2e}", flush=True)
            # loss field carries the negative recent reward so lower is better on the chart
            log.train_log("grpo", opt_step, total_opt_steps, opt_step / total_opt_steps, -recent_r, cur_lr)
    mean_reward = round(sum(reward_hist) / max(1, len(reward_hist)), 4)
    print(f"GRPO finished in {time.perf_counter() - t0:.1f}s (steps={opt_step}, tied={skipped_tied}, mean_reward={mean_reward:+.3f}).", flush=True)
    return {"prompts": len(selected), "opt_steps": opt_step, "skipped_tied": skipped_tied, "mean_reward": mean_reward}


# --------------------------------------------------------------------------------------
# Shared text building (needs a tokenizer)
# --------------------------------------------------------------------------------------
def sft_rows(data: dict) -> List[dict]:
    return data["v6_short"] + data["v6_fp"] + data["master_short"]


def build_sft_texts(tokenizer, data: dict) -> List[str]:
    texts = []
    for r in sft_rows(data):
        rendered = tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
        reps = int(r.get("upsample", 2 if r.get("priority") == "gold" else 1))
        texts.extend([rendered] * reps)
    return texts


def build_replay_texts(tokenizer, n_replay: int) -> List[str]:
    from datasets import load_dataset

    alpaca = load_dataset("yahma/alpaca-cleaned", split="train").shuffle(seed=42).select(range(n_replay))
    out = []
    for row in alpaca:
        u = row["instruction"].strip()
        if row.get("input", "").strip():
            u += "\n\n" + row["input"].strip()
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": u}, {"role": "assistant", "content": row["output"].strip()}]
        out.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))
    return out


def n_replay_for(n_sft: int, ratio: float, smoke: bool) -> int:
    return max(20 if smoke else 120, int(n_sft * ratio / max(1e-6, 1.0 - ratio)))


def build_cpt_texts(data: dict, eos_token: str, sft_texts: List[str], replay_texts: List[str]) -> Tuple[List[str], dict]:
    cpt_texts: List[str] = []
    counts = {}
    for rel, weight, rows in data["cpt"]:
        valid = [r["text"].strip() for r in rows if isinstance(r.get("text"), str) and r["text"].strip()]
        counts[rel] = {"docs": len(valid), "weight": weight}
        print(f"  CPT {Path(rel).name:<40}: {len(valid):>6} x {weight}", flush=True)
        for _ in range(weight):
            cpt_texts.extend(t + eos_token for t in valid)
    n_cpt_replay = int(len(cpt_texts) * CPT_REPLAY_RATIO / max(1e-6, 1.0 - CPT_REPLAY_RATIO))
    pool = list(replay_texts) + random.Random(42).sample(sft_texts, min(len(sft_texts), n_cpt_replay))
    random.Random(42).shuffle(pool)
    cpt_texts.extend(pool[:n_cpt_replay])
    random.Random(42).shuffle(cpt_texts)
    counts["replay"] = min(n_cpt_replay, len(pool))
    return cpt_texts, counts


# --------------------------------------------------------------------------------------
# Stage 1 child process
# --------------------------------------------------------------------------------------
def run_cpt_child(args, cfg: dict) -> None:
    """Stage 1 in its own process, so full-FT optimizer state is gone before LoRA stages start."""
    log = make_logger(f"qwen3-{cfg['tag']}")
    data = load_data(args)
    from unsloth import FastLanguageModel, UnslothTrainer, UnslothTrainingArguments, is_bfloat16_supported
    import torch
    from datasets import Dataset

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bf16_ok = is_bfloat16_supported()
    plan = plan_cpt(cfg["tag"], args.cpt_mode, vram_gb, bf16_ok, args.cpt_precision)
    out_dir = Path(args.cpt_out)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    print(f"\n=== [Stage 1] CPT mode={args.cpt_mode} plan={plan} on {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GiB) ===", flush=True)
    log.status("cpt", f"Stage 1 CPT ({args.cpt_mode}) starting: bs={plan['bs']} ga={plan['ga']} fp32_master={plan['fp32_master']}")

    if plan["mode"] == "full":
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg["base_model"],
            max_seq_length=MAX_SEQ_LENGTH,
            dtype=torch.bfloat16,
            load_in_4bit=False,
            full_finetuning=True,
            float32_mixed_precision=plan["fp32_master"],
            use_gradient_checkpointing="unsloth",
        )
        lr = cfg["cpt_full_lr"]
    else:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg["base_model"],
            max_seq_length=MAX_SEQ_LENGTH,
            dtype=torch.bfloat16 if bf16_ok else None,
            load_in_4bit=plan["load_4bit"],
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=cfg["cpt_lora_r"],
            lora_alpha=cfg["cpt_lora_alpha"],
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            modules_to_save=["embed_tokens", "lm_head"],
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=42,
            use_rslora=True,
        )
        model.print_trainable_parameters()
        lr = cfg["cpt_lora_lr"]
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    sft_texts = build_sft_texts(tokenizer, data)
    replay = build_replay_texts(tokenizer, n_replay_for(len(sft_texts), float(cfg["replay_ratio"]), args.smoke))
    cpt_texts, counts = build_cpt_texts(data, tokenizer.eos_token, sft_texts, replay)
    steps_per_epoch = math.ceil(len(cpt_texts) / (plan["bs"] * plan["ga"]))
    print(f"  CPT documents: {len(cpt_texts)} | {CPT_EPOCHS} epochs | ~{steps_per_epoch * CPT_EPOCHS} optimizer steps | lr={lr}", flush=True)

    targs = dict(
        output_dir=str(OUT_DIR / f"cpt_ckpt_v6_{cfg['tag']}"),
        per_device_train_batch_size=plan["bs"],
        gradient_accumulation_steps=plan["ga"],
        warmup_ratio=CPT_WARMUP,
        num_train_epochs=CPT_EPOCHS,
        learning_rate=lr,
        fp16=not bf16_ok,
        bf16=bf16_ok,
        logging_steps=2 if args.smoke else 25,
        save_strategy="no",
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=42,
        report_to="none",
    )
    if args.smoke:
        targs["max_steps"] = 6
    if plan["mode"] == "lora":
        targs["embedding_learning_rate"] = EMBEDDING_LR
    trainer = UnslothTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=Dataset.from_dict({"text": cpt_texts}),
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_num_proc=2,
        packing=False,
        args=UnslothTrainingArguments(**targs),
    )
    trainer.add_callback(make_trainer_callback(log, "cpt"))
    try:
        stats = trainer.train()
    except torch.cuda.OutOfMemoryError:
        log.status("error", "CPT ran out of GPU memory")
        raise SystemExit(
            f"\nOut of GPU memory in Stage 1 (plan={plan}). Use a bigger GPU, or --cpt-precision bf16, or --cpt-mode lora.\n"
        )
    print(f"Stage 1 CPT done: {stats.metrics}", flush=True)
    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    out_dir.mkdir(parents=True, exist_ok=True)
    if plan["mode"] == "full":
        model = model.to(torch.bfloat16)  # fp32 master weights would double the file size
        model.save_pretrained(str(out_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(out_dir))
    else:
        adapter_dir = OUT_DIR / f"cpt_lora_adapter_v6_{cfg['tag']}"
        if adapter_dir.exists():
            shutil.rmtree(adapter_dir)
        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        model.save_pretrained_merged(str(out_dir), tokenizer, save_method="merged_16bit")
    (out_dir / "CPT_DONE.json").write_text(
        json.dumps({"mode": args.cpt_mode, "plan": plan, "metrics": stats.metrics, "docs": len(cpt_texts), "counts": counts}, indent=2),
        encoding="utf-8",
    )
    log.status("cpt", f"Stage 1 CPT finished: train_loss={stats.metrics.get('train_loss')}")
    log.close()


def run_cpt_subprocess(args, cfg: dict, log: EventLogger) -> Path:
    cpt_dir = OUT_DIR / f"cpt_base_v6_{cfg['tag']}{'_smoke' if args.smoke else ''}"
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--model", cfg["tag"], "--cpt-mode", args.cpt_mode,
           "--cpt-precision", args.cpt_precision, "--_cpt-child", "--cpt-out", str(cpt_dir)]
    if args.smoke:
        cmd.append("--smoke")
    if args.allow_missing_v6:
        cmd.append("--allow-missing-v6")
    log.close()
    print(f"Launching Stage 1 child: {' '.join(cmd)}", flush=True)
    rc = subprocess.run(cmd).returncode
    log.resync()
    if rc != 0 or not (cpt_dir / "CPT_DONE.json").exists():
        raise SystemExit(f"Stage 1 CPT failed (exit code {rc}); see the log above.")
    return cpt_dir


# --------------------------------------------------------------------------------------
# Dry run
# --------------------------------------------------------------------------------------
def dry_run(args, cfg: dict, data: dict, log: EventLogger) -> None:
    key = f"qwen3-{cfg['tag']}"
    print(f"\n=== DRY RUN {key} | data={DATA_DIR} | cpt-mode={args.cpt_mode} | grpo={args.grpo} | smoke={args.smoke} ===")
    if data["missing_v6"]:
        print(f"[WARN] missing V6 files: {data['missing_v6']}")
    log.status("setup", f"dry run for {key} (no torch)")

    cpt_docs = cpt_chars = 0
    print("\nStage 1 CPT sources (docs x weight):")
    for rel, w, rows in data["cpt"]:
        chars = sum(len(r.get("text", "")) for r in rows)
        cpt_docs += len(rows) * w
        cpt_chars += chars * w
        print(f"  {rel:<44} {len(rows):>6} x {w}  ~{est_tokens(chars * w):>10,} tokens")
    srows = sft_rows(data)
    sft_n = sum(int(r.get("upsample", 2 if r.get("priority") == "gold" else 1)) for r in srows)
    n_rep = n_replay_for(sft_n, float(cfg["replay_ratio"]), args.smoke)
    n_cpt_rep = int(cpt_docs * CPT_REPLAY_RATIO / (1 - CPT_REPLAY_RATIO))
    cpt_tokens = est_tokens(cpt_chars)
    print(f"  + ChatML replay docs: {n_cpt_rep}  | total docs ~{cpt_docs + n_cpt_rep:,} | ~{cpt_tokens:,} tokens/epoch, {CPT_EPOCHS} epochs")
    lr = cfg["cpt_full_lr"] if args.cpt_mode == "full" else cfg["cpt_lora_lr"]
    print(f"  LR={lr} (cosine, warmup {CPT_WARMUP:.0%})" + ("" if args.cpt_mode == "full" else f", LoRA r={cfg['cpt_lora_r']} alpha={cfg['cpt_lora_alpha']}, embedding LR {EMBEDDING_LR}"))

    print("\nStage 1 memory plans:")
    for name, gb, bf in (("T4 16GB", 14.7, False), ("L4 24GB", 22.0, True), ("A100 40GB", 39.6, True), ("A100 80GB", 79.2, True)):
        try:
            p = plan_cpt(cfg["tag"], args.cpt_mode, gb, bf, args.cpt_precision)
            steps = math.ceil((cpt_docs + n_cpt_rep) / (p["bs"] * p["ga"])) * CPT_EPOCHS
            print(f"  {name:<10}: bs={p['bs']} ga={p['ga']} fp32_master={p['fp32_master']} load_4bit={p['load_4bit']} -> ~{steps:,} steps")
        except SystemExit as e:
            print(f"  {name:<10}: REFUSED ({str(e).strip().splitlines()[0]})")

    sft_chars = sum(sum(len(m["content"]) for m in r["messages"]) for r in srows)
    print(f"\nStage 2 SFT (LoRA r={cfg['lora_r']}, alpha={cfg['lora_alpha']}, rsLoRA scale={cfg['lora_alpha'] / math.sqrt(cfg['lora_r']):.2f}, {SFT_EPOCHS} epochs, lr={cfg['sft_lr']}):")
    print(f"  v6_short={len(data['v6_short'])}  v6_fp={len(data['v6_fp'])}  master<= {SFT_MAX_WORDS}w={len(data['master_short'])} (dropped {data['master_long_dropped']} longer rows)")
    print(f"  rows with upsample={sft_n}  + Alpaca replay={n_rep}  | val={len(data['val'])} | ~{est_tokens(sft_chars):,} tokens")

    hn = data["hard_neg"]
    print("\nStage 3 RPO pool (before on-policy mining):")
    print(f"  static DPO={len(data['dpo_static'])}  confuser_swap={len(hn['confuser_swap'])}  padding={len(hn['padding'])}  stats={hn['stats']}")
    for kind in ("confuser_swap", "padding"):
        if hn[kind]:
            ex = hn[kind][0]
            print(f"  e.g. {kind}: Q: {ex['prompt']}\n       chosen:   {ex['chosen']}\n       rejected: {ex['rejected']}")
    pool = sft_rows(data)
    print(f"  mining pool (short gold single-turn): {len(single_turn_pairs(pool, 3, SFT_MAX_WORDS))} -> up to {cfg['mine_prompts']} prompts x K={cfg['mine_k']}")
    print(f"\nStage 4 GRPO: {'on' if args.grpo else 'off'} ({GRPO_NUM_PROMPTS} prompts x G={GRPO_GROUP_SIZE}, length penalty > {GRPO_LENGTH_LIMIT} words)")
    print("\nEval sets: " + ", ".join(f"{s}={len(r)}" for s, r in data["sets"].items()) + " (v3 on the final winner only)")

    # A few fake events that follow docs/V6_LIVE_EVENTS.md exactly.
    log.status("cpt", "dry run: fake CPT progress")
    log.train_log("cpt", 10, 100, 0.2, 1.2345, 1.5e-5)
    log.train_log("sft", 50, 100, 1.0, 0.8, 6e-5, eval_loss=0.9)
    dev = data["sets"]["dev80"][:3]
    details = [detail_row(it, it.get("reference_answer", "")) for it in dev]
    for row in details:
        log.eval_item("sft_epoch1", "dev80", row)
    log.stage_result("sft_epoch1", "dev80", summarize_rows(details))
    log.stage_result("sft", "dev80", summarize_rows(details), winner=True)
    log.status("done", "dry run finished (no training happened)")
    log.close()
    print(f"\nWrote fake events to {log.path} (last seq={log.seq}). Dry run OK.")


# --------------------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------------------
def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def zip_dir(src: Path, dst: Path, compress: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED, allowZip64=True) as zf:
        for fp in sorted(src.rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname=fp.relative_to(src))


def train(args, cfg: dict, data: dict, log: EventLogger) -> None:
    t0 = time.perf_counter()
    tag = cfg["tag"]
    key = f"qwen3-{tag}"
    smoke = args.smoke
    gpu, vram_gb, bf16_ok = gpu_info()
    if args.cpt_dir:
        cpt_plan = {"mode": "given", "dir": args.cpt_dir}
    else:
        cpt_plan = plan_cpt(tag, args.cpt_mode, vram_gb, bf16_ok, args.cpt_precision)  # fail early if too small
    log.status("setup", f"{key} on {gpu} ({vram_gb:.1f} GiB), cpt_mode={args.cpt_mode}, grpo={args.grpo}, smoke={smoke}")
    print(f"GPU {gpu} ({vram_gb:.1f} GiB) bf16={bf16_ok} | Stage 1 plan: {cpt_plan}", flush=True)

    # Stage 1 (child process)
    if args.cpt_dir:
        cpt_dir = Path(args.cpt_dir)
        if not (cpt_dir / "config.json").exists():
            raise SystemExit(f"--cpt-dir {cpt_dir} has no config.json")
        log.status("cpt", f"Reusing CPT base at {cpt_dir}")
    else:
        cpt_dir = run_cpt_subprocess(args, cfg, log)
    cpt_info = json.loads((cpt_dir / "CPT_DONE.json").read_text(encoding="utf-8")) if (cpt_dir / "CPT_DONE.json").exists() else {}

    # Imported only now, so this process holds no CUDA context while the CPT child trains.
    import torch
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only
    from datasets import Dataset, concatenate_datasets
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    load_4bit = vram_gb < 20.0
    bs, ga = (cfg["l4_bs"], cfg["l4_ga"]) if not load_4bit else (1, 8)
    rslora_scale = cfg["lora_alpha"] / math.sqrt(cfg["lora_r"])
    log.status("sft", f"Loading CPT base + LoRA r={cfg['lora_r']} (rsLoRA scale {rslora_scale:.2f})")
    print(f"\n=== [Stage 2] Loading CPT base {cpt_dir} | 4bit={load_4bit} | LoRA r={cfg['lora_r']} alpha={cfg['lora_alpha']} (scale {rslora_scale:.2f}) ===", flush=True)
    os.environ["UNSLOTH_ENABLE_FULL_FINETUNING"] = "0"
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(cpt_dir),
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=torch.bfloat16 if bf16_ok else None,
        load_in_4bit=load_4bit,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg["lora_r"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
        use_rslora=True,
    )
    model.print_trainable_parameters()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    sets = data["sets"]
    dev = sets["dev80"]
    v12 = sets["v1"] + sets["v2"]
    eval_bs = cfg["eval_bs"]
    all_answers: Dict[str, List[dict]] = {}

    sft_texts = build_sft_texts(tokenizer, data)
    replay_texts = build_replay_texts(tokenizer, n_replay_for(len(sft_texts), float(cfg["replay_ratio"]), smoke))
    val_texts = [tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False) for r in data["val"]]
    combined_sft = concatenate_datasets([Dataset.from_dict({"text": sft_texts}), Dataset.from_dict({"text": replay_texts})]).shuffle(seed=42)
    val_ds = Dataset.from_dict({"text": val_texts})
    print(f"SFT rows: {len(combined_sft)} (SL={len(sft_texts)}, Alpaca={len(replay_texts)}) | val={len(val_ds)}", flush=True)
    FastLanguageModel.for_training(model)

    class EpochDevQACallback(TrainerCallback):
        def __init__(self) -> None:
            self.records: List[tuple] = []

        def on_evaluate(self, args_, state, control, metrics=None, model=None, **kwargs):
            if model is None:
                return
            ev_loss = float(metrics.get("eval_loss", 99.0)) if metrics else 99.0
            ep = int(round(state.epoch or 0))
            orig_side = tokenizer.padding_side
            dsum, ddet = run_batched_eval(model, tokenizer, dev, f"SFT_EP{ep}", f"sft_epoch{ep}", log, 144, eval_bs)
            all_answers[f"sft_epoch{ep}/dev80"] = ddet
            tokenizer.padding_side = orig_side
            FastLanguageModel.for_training(model)
            model.train()
            passed = int(dsum["combined"]["passed"])
            conc = float(dsum["combined"]["concept_hit_pct"])
            self.records.append(((passed, conc, -ev_loss), ep, snapshot_lora(model), {"epoch": ep, "eval_loss": round(ev_loss, 4), "dev_passed": passed, "dev_concept_pct": conc}))
            self.records.sort(key=lambda x: x[0], reverse=True)

    ep_cb = EpochDevQACallback()
    sft_args = dict(
        output_dir=str(OUT_DIR / f"sft_ckpt_v6_{tag}"),
        per_device_train_batch_size=bs,
        gradient_accumulation_steps=ga,
        warmup_ratio=0.08,
        num_train_epochs=SFT_EPOCHS,
        learning_rate=cfg["sft_lr"],
        fp16=not bf16_ok,
        bf16=bf16_ok,
        logging_steps=2 if smoke else 25,
        eval_strategy="epoch",
        save_strategy="no",
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=42,
        report_to="none",
    )
    sft_trainer = build_sft_trainer(SFTTrainer, model=model, tokenizer=tokenizer, train_dataset=combined_sft, eval_dataset=val_ds, args=build_sft_config(SFTConfig, sft_args))
    sft_trainer.add_callback(make_trainer_callback(log, "sft"))
    sft_trainer.add_callback(ep_cb)
    sft_trainer = train_on_responses_only(sft_trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")
    sft_stats = sft_trainer.train()
    print(f"Stage 2 SFT done: {sft_stats.metrics}", flush=True)
    if not ep_cb.records:
        raise SystemExit("No SFT epoch evaluations were recorded; cannot pick an epoch.")

    top1_key, top1_ep, best_state, top1_meta = ep_cb.records[0]
    soup_used = False
    if len(ep_cb.records) >= 2:
        _, top2_ep, st2, _ = ep_cb.records[1]
        soup_state = {k: (0.60 * best_state[k].float() + 0.40 * st2[k].float()).to(best_state[k].dtype) for k in best_state}
        restore_lora(model, soup_state)
        soup_sum, soup_det = run_batched_eval(model, tokenizer, dev, f"SOUP_EP{top1_ep}_{top2_ep}", "sft_soup", log, 144, eval_bs)
        all_answers["sft_soup/dev80"] = soup_det
        soup_key = (int(soup_sum["combined"]["passed"]), float(soup_sum["combined"]["concept_hit_pct"]))
        if soup_key > (top1_key[0], top1_key[1]):
            best_state, soup_used = soup_state, True
        else:
            restore_lora(model, best_state)
        print(f"  [LoRA soup] {'kept soup' if soup_used else f'kept epoch {top1_ep}'} ({soup_key} vs {(top1_key[0], top1_key[1])})", flush=True)
    else:
        restore_lora(model, best_state)
    del sft_trainer, combined_sft, val_ds
    gc.collect()
    torch.cuda.empty_cache()

    def eval_stage(stage: str, label: str):
        dsum, ddet = run_batched_eval(model, tokenizer, dev, f"{label}_DEV", stage, log, 144, eval_bs)
        vsum, vdet = run_batched_eval(model, tokenizer, v12, f"{label}_V1V2", stage, log, 192, eval_bs)
        all_answers[f"{stage}/dev80"] = ddet
        all_answers[f"{stage}/v1v2"] = vdet
        return dsum, vsum, vdet

    log.status("eval", "Scoring Stage 2 (SFT) on dev-80, v1, v2")
    s2_snap = snapshot_lora(model)
    s2_dev, s2_v12, s2_det = eval_stage("sft", "V6_SFT")

    # Stage 3
    log.status("rpo", "Stage 3: on-policy mining + fact-bank hard negatives + gentle RPO")
    pool_rows = sft_rows(data)
    onpolicy = mine_on_policy_facttune_pairs(model, tokenizer, pool_rows, 8 if smoke else cfg["mine_prompts"], cfg["mine_k"])
    hn = data["hard_neg"]
    combined_dpo = onpolicy + data["dpo_static"] + hn["confuser_swap"] + hn["padding"]
    print(f"RPO pool: {len(combined_dpo)} (on_policy={len(onpolicy)}, static={len(data['dpo_static'])}, swap={len(hn['confuser_swap'])}, padding={len(hn['padding'])})", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    rpo_stats = run_stage3_gentle_rpo(model, tokenizer, combined_dpo, cfg["dpo_lr"], log)
    log.status("eval", "Scoring Stage 3 (RPO)")
    s3_snap = snapshot_lora(model)
    s3_dev, s3_v12, s3_det = eval_stage("rpo", "V6_RPO")

    candidates = [("STAGE2_SFT", "sft", s2_snap, s2_dev, s2_v12, s2_det), ("STAGE3_RPO", "rpo", s3_snap, s3_dev, s3_v12, s3_det)]
    grpo_stats = None
    if args.grpo:
        log.status("grpo", "Stage 4: verifiable-reward GRPO")
        gc.collect()
        torch.cuda.empty_cache()
        grpo_stats = run_stage4_verifiable_grpo(model, tokenizer, pool_rows, cfg["grpo_lr"], log, 4 if smoke else GRPO_NUM_PROMPTS)
        log.status("eval", "Scoring Stage 4 (GRPO)")
        s4_snap = snapshot_lora(model)
        s4_dev, s4_v12, s4_det = eval_stage("grpo", "V6_GRPO")
        candidates.append(("STAGE4_GRPO", "grpo", s4_snap, s4_dev, s4_v12, s4_det))

    # Selection on dev-80 only (V5 gate): no CJK drift first, then passed, then concept %.
    def gate_key(entry):
        dsum = entry[3]
        return (1 if dsum["audit"]["cjk_drift_count"] == 0 else 0, int(dsum["combined"]["passed"]), float(dsum["combined"]["concept_hit_pct"]))

    winner_name, winner_stage, winner_snap, win_dev, win_v12, win_det = max(candidates, key=gate_key)
    restore_lora(model, winner_snap)
    log.stage_result(winner_stage, "dev80", win_dev["combined"], winner=True)
    print(f"\n>>> [DEV-80 GATE] winner = {winner_name} (dev {win_dev['combined']['passed']}/{win_dev['combined']['total']}) | v1+v2 {win_v12['combined']['passed']}/{win_v12['combined']['total']}", flush=True)

    log.status("eval", f"Scoring eval v3 once, on the winner ({winner_name})")
    v3_sum, v3_det = run_batched_eval(model, tokenizer, sets["v3"], "V6_FINAL_V3", "final", log, 192, eval_bs)
    all_answers["final/v3"] = v3_det

    # Outputs
    log.status("done", "Saving summaries and the merged 16-bit model")
    drive_ok = DRIVE_ROOT.exists()
    dest = DRIVE_DIR if drive_ok else OUT_DIR
    sfx = "_smoke" if smoke else ""
    summary = {
        "model_key": key,
        "version": "v6" + sfx,
        "base_model": cfg["base_model"],
        "cpt_mode": args.cpt_mode,
        "cpt": cpt_info,
        "lora_r": cfg["lora_r"],
        "lora_alpha": cfg["lora_alpha"],
        "rslora_scale": round(rslora_scale, 3),
        "grpo_enabled": bool(args.grpo),
        "soup_used": soup_used,
        "top_sft_epoch": top1_meta,
        "all_sft_epochs": [r[3] for r in ep_cb.records],
        "winner_stage": winner_name,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "on_policy_pairs_mined": len(onpolicy),
        "hard_negatives": {"confuser_swap": len(hn["confuser_swap"]), "padding": len(hn["padding"]), "stats": hn["stats"]},
        "total_dpo_pairs": len(combined_dpo),
        "rpo_stats": rpo_stats,
        "grpo_stats": grpo_stats,
        "stages": {
            c[1]: {"dev80": c[3], "v1v2": c[4]} for c in candidates
        },
        "winner": {"dev80": win_dev, "v1v2": win_v12, "v3": v3_sum},
        "run_id": log.run_id,
        "events_file": str(log.path),
    }
    summary_path = OUT_DIR / f"eval_summary_{key}_v6{sfx}.json"
    full_path = OUT_DIR / f"eval_full_{key}_v6{sfx}.json"
    save_json(summary_path, summary)
    save_json(full_path, {"summary": summary, "answers": all_answers, "winner_items": {"v1v2": win_det, "v3": v3_det}})
    both_path = OUT_DIR / f"eval_summary_v6_both{sfx}.json"
    both = {}
    for src in (dest / both_path.name, both_path):  # keep the other model's entry from an earlier session
        if src.exists():
            try:
                both.update(json.loads(src.read_text(encoding="utf-8")))
            except Exception:
                pass
    both[key] = summary
    save_json(both_path, both)
    if drive_ok:
        for p in (summary_path, full_path, both_path):
            shutil.copy2(p, dest / p.name)

    merged_dir = OUT_DIR / f"merged_{key}_v6{sfx}"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")
    save_json(merged_dir / "eval_summary_v6.json", summary)
    if smoke:  # the merge itself is the test; a throwaway 3-8 GB zip on Drive is not
        print(f"Merged 16-bit model -> {merged_dir} (smoke: not zipped to Drive)", flush=True)
    else:
        merged_zip = dest / f"merged_{key}_v6{sfx}.zip"
        zip_dir(merged_dir, merged_zip, compress=False)
        print(f"Merged 16-bit model -> {merged_dir} | zip -> {merged_zip} ({merged_zip.stat().st_size / 2**30:.2f} GiB)", flush=True)

    if args.cpt_mode == "lora":
        lora_dir = OUT_DIR / f"lora_{key}_v6{sfx}"
        if lora_dir.exists():
            shutil.rmtree(lora_dir)
        model.save_pretrained(str(lora_dir))
        tokenizer.save_pretrained(str(lora_dir))
        st_path = lora_dir / "adapter_model.safetensors"
        if st_path.exists():
            tensors = {}
            with safe_open(str(st_path), framework="pt", device="cpu") as f:
                metadata = f.metadata() or {"format": "pt"}
                for k in f.keys():
                    t = f.get_tensor(k)
                    tensors[k] = t.to(torch.bfloat16) if t.is_floating_point() and t.dtype != torch.bfloat16 else t
            save_file(tensors, str(st_path), metadata=metadata)
        (lora_dir / "README_V6.txt").write_text(
            "Stage 2-4 LoRA adapter. Its base is the CPT-merged model (merged_*_v6 minus this adapter), not the original "
            "Hugging Face base. The CPT LoRA adapter (relative to the original base) is in cpt_lora_adapter.zip.\n",
            encoding="utf-8",
        )
        zip_dir(lora_dir, dest / f"lora_{key}_v6{sfx}.zip", compress=True)
        cpt_adapter = OUT_DIR / f"cpt_lora_adapter_v6_{tag}"
        if cpt_adapter.exists():
            zip_dir(cpt_adapter, dest / f"cpt_lora_adapter_{key}_v6{sfx}.zip", compress=True)
        print(f"Saved LoRA adapters to {dest}", flush=True)

    w, c3 = win_v12["combined"], v3_sum["combined"]
    msg = (
        f"ALL_DONE V6-{tag.upper()} winner={winner_name} | dev {win_dev['combined']['passed']}/{win_dev['combined']['total']} | "
        f"v1+v2 {w['passed']}/{w['total']} ({w['strict_pass_pct']}% keyword) | v3 {c3['passed']}/{c3['total']} ({c3['strict_pass_pct']}% keyword) | "
        f"{summary['elapsed_min']:.1f} min"
    )
    print("\n" + msg, flush=True)
    log.status("done", msg)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # Windows consoles cannot print every Sinhala/Tamil character
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="SRI-LANKA-GPT V6 trainer", formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--model", choices=["1.7b", "4b"], required=True)
    ap.add_argument("--cpt-mode", choices=["full", "lora"], default="full")
    ap.add_argument("--cpt-precision", choices=["auto", "bf16", "fp32"], default="auto",
                    help="full-FT CPT: auto uses fp32 master weights when they fit, else pure bf16")
    ap.add_argument("--cpt-dir", default=None, help="reuse a saved CPT base (skips Stage 1)")
    ap.add_argument("--grpo", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--smoke", action="store_true", help="~40 rows per dataset, tiny step counts")
    ap.add_argument("--dry-run", action="store_true", help="build datasets, print counts, write fake events; no torch")
    ap.add_argument("--allow-missing-v6", action="store_true", help="run without the V6 data files (testing only)")
    ap.add_argument("--_cpt-child", dest="cpt_child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--cpt-out", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    cfg = MODEL_CONFIGS[args.model]

    if args.cpt_child:
        run_cpt_child(args, cfg)
        return

    log = make_logger(f"qwen3-{cfg['tag']}")
    try:
        data = load_data(args)
        if args.dry_run:
            dry_run(args, cfg, data, log)
            return
        train(args, cfg, data, log)
    except SystemExit as e:
        if not args.dry_run and e.code not in (0, None):
            log.status("error", str(e).strip()[:500])
        raise
    except Exception as e:
        log.status("error", f"{type(e).__name__}: {e}"[:500])
        raise
    finally:
        log.close()


if __name__ == "__main__":
    main()
