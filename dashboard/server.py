#!/usr/bin/env python3
"""V6 live training dashboard (port 7862).

Watches a training run as it happens: loss curves, every eval question with the
model's answer, and a live AI verdict (CORRECT / PARTIAL / WRONG) from the
user's own subscriptions through headless CLIs (no API keys):

  claude       claude -p --model <sonnet|haiku|opus> --output-format json   (prompt on stdin)
  antigravity  agy --input-format stream-json --output-format stream-json --model <id> --mode plan

Event sources (switchable in the UI):
  remote  GET {url}/events?since={seq}&token={t} every 3 s (Colab + cloudflared tunnel)
  file    tail a local events.jsonl
  replay  play a saved events.jsonl back at a chosen speed

The event protocol is docs/V6_LIVE_EVENTS.md. Everything received is saved to
dashboard/runs/<run_id>/events.jsonl and verdicts to .../verdicts.jsonl.

  python dashboard/server.py                # http://127.0.0.1:7862
  python dashboard/server.py --no-judge     # start with judging paused
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import datacheck as dc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS_DIR = HERE / "runs"
STATIC_DIR = HERE / "static"
CONFIG_PATH = HERE / "config.json"
AGY_CACHE = HERE / ".agy_models.json"
FACT_BANK = ROOT / "data/facts/fact_bank.jsonl"
DC_DEFAULT_FOLDER = ROOT / "outputs/datagen_v6_out"

GOLD_FILES = [
    ROOT / "data/eval/sri_lanka_eval.jsonl",
    ROOT / "data/eval/sri_lanka_eval_v2.jsonl",
    ROOT / "data/eval/sri_lanka_eval_v3.jsonl",
    ROOT / "data/sft/sri_lanka_dev_qa.jsonl",
]
SETS = ["dev80", "v1", "v2", "v3"]
VERDICTS = ("CORRECT", "PARTIAL", "WRONG")
TARGET_PCT = 90.0
JUDGE_TIMEOUT_S = 180
BATCH_WAIT_S = 15  # wait this long for a batch to fill while the source is live
REMOTE_POLL_S = 3
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

CLAUDE_MODELS = [
    {"id": "sonnet", "name": "Sonnet (latest, live judge)"},
    {"id": "haiku", "name": "Haiku (fast, cheap)"},
    {"id": "opus", "name": "Opus (strongest)"},
]
AGY_DEFAULT_MODELS = [
    {"id": i, "name": i}
    for i in (
        "gemini-helium-low", "gemini-helium-medium", "gemini-helium-high",
        "gemini-4-carbon-low", "gemini-4-carbon-medium", "gemini-4-carbon-high",
        "gemini-4-neon-low", "gemini-4-neon-medium", "gemini-4-neon-high",
        "gemini-4-hydrogen-low", "gemini-4-hydrogen-medium", "gemini-4-hydrogen-high",
        "claude-sonnet-5-5-medium", "claude-opus-5-5-medium",
    )
]

RUBRIC = """CORRECT = the answer states the gold fact (any wording) and adds no wrong claim that matters to the question; for a false-premise question it rejects the premise and gives the right fact.
PARTIAL = the core fact is right but the answer is incomplete, hedged, or also contains a clear factual error.
WRONG   = the core fact is wrong or missing, or a false premise is accepted."""

LIMIT_RE = re.compile(
    r"usage limit|limit reached|hit your limit|rate.?limit|quota|resource.?exhausted|exhausted|"
    r"too many requests|\b429\b|credit balance|out of credits|weekly limit|session limit",
    re.I,
)
AUTH_RE = re.compile(
    r"/login|please log ?in|not logged in|sign ?in|signed out|authenticat|unauthori[sz]ed|"
    r"invalid api key|oauth|token (has )?expired|\b401\b|credentials",
    re.I,
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_ts(ts: Any) -> Optional[float]:
    if not isinstance(ts, str):
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def safe_name(run_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", run_id)[:120] or "run"


def set_of(item_id: str) -> str:
    if item_id.startswith("dev_"):
        return "dev80"
    if item_id.startswith("eval_v3__"):
        return "v3"
    if item_id.startswith("eval_v2__"):
        return "v2"
    if item_id.startswith("eval__"):
        return "v1"
    return "other"


def load_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def load_gold() -> dict[str, dict]:
    gold: dict[str, dict] = {}
    for p in GOLD_FILES:
        if p.exists():
            for it in load_jsonl(p):
                gold[it["id"]] = it
    return gold


def concept_groups(item: dict) -> list[list[str]]:
    return item.get("required_concepts") or [[k] for k in item.get("expected_keywords", [])]


# --------------------------------------------------------------------------- run state


class RunState:
    """Everything known about one run_id.

    One run_id can hold several models trained one after another (e.g. qwen3-1.7b then qwen3-4b) that
    emit the same stage names and item ids, so items, stage results, verdicts, the answer cache and the
    loss curve are all kept per model_key.
    """

    def __init__(self, hub: "Hub", run_id: str, persist: bool):
        self.hub = hub
        self.run_id = run_id
        self.dir = RUNS_DIR / safe_name(run_id)
        self.persist = persist
        self.model_key: Optional[str] = None  # model_key of the latest event of any type
        self.active_model: Optional[str] = None  # model_key of the latest status / train_log event
        self.first_model: Optional[str] = None  # first model_key seen; owns legacy verdicts without model_key
        self.models: list[str] = []  # in order of first appearance
        self.mstatus: dict[str, dict] = {}  # model -> {stage, status_stage, status_message}
        self.stage: Optional[str] = None
        self.status_message = ""
        self.status_stage: Optional[str] = None
        self.first_ts: Optional[str] = None
        self.last_ts: Optional[str] = None
        self.seqs: set[int] = set()
        self.last_seq = -1
        self.n_events = 0
        self.tr: dict[str, dict] = {}  # model -> {train, boundaries, stage, offset, last}
        self.items: dict[str, dict] = {}  # "model|stage|id" -> item record
        self.eval_stages: list[str] = []  # union over models (kept for older clients)
        self.eval_stages_by: dict[str, list[str]] = {}  # model -> stages in order
        self.stage_results: dict[str, dict] = {}  # "model|stage|set" -> event
        self.verdicts: dict[str, dict] = {}  # "model|stage|id" -> verdict record
        self.answer_cache: dict[tuple[str, str], dict] = {}  # (model, hash(id, answer)) -> verdict record
        self.legacy_verdicts: dict[str, dict] = {}  # "stage|id" -> verdict saved before per-model keys
        self.legacy_cache: dict[str, dict] = {}  # answer_hash -> legacy verdict
        self.judge_state: dict[str, str] = {}  # key -> pending|judging|done|error
        self.attempts: dict[str, int] = {}
        self.queued_at: dict[str, float] = {}
        self.rev = 0
        self._events_fh = None
        self._load_verdicts()

    # ---- persistence
    def _load_verdicts(self) -> None:
        p = self.dir / "verdicts.jsonl"
        if not p.exists():
            return
        for v in load_jsonl(p):
            m = v.get("model_key")
            if m:
                self.verdicts[f"{m}|{v.get('stage')}|{v.get('id')}"] = v
                if v.get("answer_hash"):
                    self.answer_cache[(m, v["answer_hash"])] = v
            else:
                # Written before verdicts carried model_key: they belong to the run's first model,
                # which is only known once events are read (see _add_item).
                self.legacy_verdicts[f"{v.get('stage')}|{v.get('id')}"] = v
                if v.get("answer_hash"):
                    self.legacy_cache[v["answer_hash"]] = v

    def preload_events(self) -> None:
        p = self.dir / "events.jsonl"
        if p.exists():
            for ev in load_jsonl(p):
                self.ingest(ev, write=False)

    def _write_event(self, ev: dict) -> None:
        if not self.persist:
            return
        if self._events_fh is None:
            self.dir.mkdir(parents=True, exist_ok=True)
            self._events_fh = (self.dir / "events.jsonl").open("a", encoding="utf-8")
        self._events_fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
        self._events_fh.flush()

    def save_verdict(self, rec: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        with (self.dir / "verdicts.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def close(self) -> None:
        if self._events_fh:
            self._events_fh.close()
            self._events_fh = None

    # ---- ingest
    def ingest(self, ev: dict, write: bool = True) -> bool:
        seq = ev.get("seq")
        if isinstance(seq, int):
            if seq in self.seqs:
                return False
            self.seqs.add(seq)
            self.last_seq = max(self.last_seq, seq)
        self.n_events += 1
        if write:
            self._write_event(ev)
        ts = ev.get("ts")
        if ts:
            self.first_ts = self.first_ts or ts
            self.last_ts = ts
        m = ev.get("model_key") or self.model_key or "unknown"
        self.model_key = m
        if self.first_model is None:
            self.first_model = m
        if m not in self.models:
            self.models.append(m)
        ms = self.mstatus.setdefault(m, {"stage": None, "status_stage": None, "status_message": ""})
        t = ev.get("type")
        if t in ("status", "train_log"):
            self.active_model = m
        if t == "status":
            self.status_stage = ev.get("stage")
            self.status_message = ev.get("message", "")
            self.stage = ev.get("stage") or self.stage
            ms["status_stage"] = ev.get("stage")
            ms["status_message"] = ev.get("message", "")
            ms["stage"] = ev.get("stage") or ms["stage"]
        elif t == "train_log":
            self._add_train(ev, m, ms)
        elif t == "eval_item":
            self._add_item(ev, m)
        elif t == "stage_result":
            st = ev.get("stage", "?")
            self._note_stage(m, st)
            self.stage_results[f"{m}|{st}|{ev.get('set')}"] = ev
        self.rev += 1
        return True

    def _note_stage(self, model: str, stage: str) -> None:
        if stage not in self.eval_stages:
            self.eval_stages.append(stage)
        lst = self.eval_stages_by.setdefault(model, [])
        if stage not in lst:
            lst.append(stage)

    def _add_train(self, ev: dict, model: str, ms: dict) -> None:
        # The cumulative step ("gstep") restarts at 0 for each model.
        tr = self.tr.setdefault(model, {"train": [], "boundaries": [], "stage": None, "offset": 0, "last": 0})
        stage = ev.get("stage", "?")
        step = ev.get("step") or 0
        if stage != tr["stage"]:
            if tr["stage"] is not None:
                tr["offset"] += tr["last"]
            tr["stage"] = stage
            tr["last"] = 0
            tr["boundaries"].append({"stage": stage, "gstep": tr["offset"]})
        tr["last"] = max(tr["last"], int(ev.get("max_steps") or 0), int(step))
        if self.status_stage is None:
            self.stage = stage
        if ms["status_stage"] is None:
            ms["stage"] = stage
        tr["train"].append({
            "stage": stage,
            "step": step,
            "max_steps": ev.get("max_steps"),
            "gstep": tr["offset"] + step,
            "epoch": ev.get("epoch"),
            "loss": ev.get("loss"),
            "lr": ev.get("lr"),
            "eval_loss": ev.get("eval_loss"),
            "ts": ev.get("ts"),
        })

    def _add_item(self, ev: dict, model: str) -> None:
        stage = ev.get("stage", "?")
        item_id = ev.get("id", "?")
        key = f"{model}|{stage}|{item_id}"
        self._note_stage(model, stage)
        gold = self.hub.gold.get(item_id, {})
        answer = ev.get("answer") or ""
        ahash = hashlib.sha1(f"{item_id}\x00{answer.strip()}".encode("utf-8")).hexdigest()[:16]
        if model == self.first_model:
            # Adopt a verdict saved before verdicts carried model_key (in memory only; the file is unchanged).
            legacy = self.legacy_verdicts.pop(f"{stage}|{item_id}", None)
            if legacy is not None and key not in self.verdicts:
                self.verdicts[key] = {**legacy, "model_key": model}
            lc = self.legacy_cache.get(ahash)
            if lc is not None and (model, ahash) not in self.answer_cache:
                self.answer_cache[(model, ahash)] = {**lc, "model_key": model}
        rec = {
            "key": key,
            "model": model,
            "stage": stage,
            "set": ev.get("set") or set_of(item_id),
            "id": item_id,
            "question": ev.get("question") or gold.get("question", ""),
            "answer": answer,
            "keyword_pass": bool(ev.get("keyword_pass")),
            "concept_rate": ev.get("concept_rate"),
            "n_words": ev.get("n_words") if ev.get("n_words") is not None else len(answer.split()),
            "ts": ev.get("ts"),
            "seq": ev.get("seq"),
            "category": gold.get("category") or ("v1_core" if set_of(item_id) == "v1" else "?"),
            "pillar": gold.get("pillar", "?"),
            "gold_concepts": concept_groups(gold) if gold else [],
            "forbidden": gold.get("forbidden_concepts", []),
            "reference_answer": gold.get("reference_answer", ""),
            "gold_found": bool(gold),
            "answer_hash": ahash,
        }
        self.items[key] = rec
        if key in self.verdicts:
            self.judge_state[key] = "done"
        elif (model, ahash) in self.answer_cache:
            cached = dict(self.answer_cache[(model, ahash)])
            cached.update({"stage": stage, "set": rec["set"], "model_key": model, "cached": True, "ts": now_iso()})
            self.verdicts[key] = cached
            self.judge_state[key] = "done"
            self.save_verdict(cached)
        else:
            self.judge_state[key] = "pending"
            self.queued_at[key] = time.time()
        rec["rev"] = self.rev + 1

    def touch(self, key: str) -> None:
        self.rev += 1
        if key in self.items:
            self.items[key]["rev"] = self.rev

    # ---- views
    def item_view(self, rec: dict) -> dict:
        v = self.verdicts.get(rec["key"])
        out = dict(rec)
        out["judge_state"] = self.judge_state.get(rec["key"], "pending")
        if v:
            out.update({
                "verdict": v.get("verdict"),
                "reason": v.get("reason", ""),
                "judge_provider": v.get("judge_provider"),
                "judge_model": v.get("judge_model"),
                "judge_cached": bool(v.get("cached")),
            })
        return out

    def pending_keys(self, sets: list[str], model: Optional[str] = None) -> list[str]:
        return [
            k for k, s in self.judge_state.items()
            if s == "pending" and self.items.get(k, {}).get("set") in sets
            and (model is None or self.items[k].get("model") == model)
        ]

    def pick_model(self, model: Optional[str]) -> Optional[str]:
        """The requested model if this run has it, else the active one (latest status / train_log)."""
        if model and model in self.models:
            return model
        return self.active_model or (self.models[-1] if self.models else None)

    def train_of(self, model: Optional[str]) -> dict:
        return self.tr.get(model or "", {"train": [], "boundaries": []})

    def model_summary(self) -> list[dict]:
        """Per model and set: fully correct at the winner stage (or the latest stage that has the set)."""
        out = []
        for m in self.models:
            stages = self.eval_stages_by.get(m, [])
            if not stages:
                out.append({"model": m, "winner_stage": None, "sets": {}})
                continue
            winner = None
            for st in stages:
                if any(self.stage_results.get(f"{m}|{st}|{s}", {}).get("winner") for s in SETS):
                    winner = st
            rows_by: dict[tuple[str, str], list[dict]] = {}
            for r in self.items.values():
                if r["model"] == m:
                    rows_by.setdefault((r["stage"], r["set"]), []).append(r)
            sets = {}
            for s in SETS:
                st = winner if winner and (winner, s) in rows_by else next(
                    (x for x in reversed(stages) if (x, s) in rows_by), None)
                if st is None:
                    continue
                rows = rows_by[(st, s)]
                correct = judged = 0
                for r in rows:
                    v = self.verdicts.get(r["key"], {}).get("verdict")
                    if v in VERDICTS:
                        judged += 1
                        correct += v == "CORRECT"
                sets[s] = {"stage": st, "n": len(rows), "judged": judged, "correct": correct,
                           "fc_pct": round(100 * correct / judged, 1) if judged else None}
            out.append({"model": m, "winner_stage": winner, "sets": sets})
        return out

    def scoreboard(self, stage: Optional[str], model: Optional[str] = None) -> dict:
        model = self.pick_model(model)
        stages = self.eval_stages_by.get(model, []) if model else []
        if stage is None:
            stage = stages[-1] if stages else None
        mrows = [r for r in self.items.values() if r["model"] == model]
        rows = [r for r in mrows if r["stage"] == stage]

        def agg(group_rows: list[dict]) -> dict:
            n = len(group_rows)
            kw = sum(1 for r in group_rows if r["keyword_pass"])
            counts = {v: 0 for v in VERDICTS}
            for r in group_rows:
                v = self.verdicts.get(r["key"], {}).get("verdict")
                if v in counts:
                    counts[v] += 1
            judged = sum(counts.values())
            return {
                "n": n,
                "kw_pass": kw,
                "kw_pct": round(100 * kw / n, 1) if n else None,
                "judged": judged,
                **{v.lower(): counts[v] for v in VERDICTS},
                "fc_pct": round(100 * counts["CORRECT"] / judged, 1) if judged else None,
            }

        def by(field: str) -> list[dict]:
            groups: dict[str, list[dict]] = {}
            for r in rows:
                groups.setdefault(r[field], []).append(r)
            order = SETS if field == "set" else sorted(groups)
            return [{"name": g, **agg(groups[g])} for g in order if g in groups]

        comparison = []
        for st in stages:
            st_rows = [r for r in mrows if r["stage"] == st]
            per_set = {}
            for s in SETS:
                sr = self.stage_results.get(f"{model}|{st}|{s}")
                srows = [r for r in st_rows if r["set"] == s]
                if not sr and not srows:
                    continue
                per_set[s] = {
                    "strict_pct": sr.get("strict_pct") if sr else None,
                    "concept_pct": sr.get("concept_pct") if sr else None,
                    "passed": sr.get("passed") if sr else None,
                    "total": sr.get("total") if sr else None,
                    "winner": bool(sr.get("winner")) if sr else False,
                    **{f"judge_{k}": v for k, v in agg(srows).items()},
                }
            comparison.append({"stage": st, "sets": per_set, "overall": agg(st_rows)})

        return {
            "model": model,
            "models": self.models,
            "active_model": self.active_model,
            "model_summary": self.model_summary(),
            "stage": stage,
            "stages": stages,
            "target_pct": TARGET_PCT,
            "overall": agg(rows),
            "by_set": by("set"),
            "by_category": by("category"),
            "by_pillar": by("pillar"),
            "comparison": comparison,
        }


# --------------------------------------------------------------------------- judge CLIs


def resolve_claude() -> Optional[str]:
    exe = shutil.which("claude")
    if exe and exe.lower().endswith((".cmd", ".bat")):
        # The npm shim is a batch file; call the real binary so argv (incl. "") passes cleanly.
        real = Path(exe).parent / "node_modules/@anthropic-ai/claude-code/bin/claude.exe"
        if real.exists():
            return str(real)
    return exe


def resolve_agy() -> Optional[str]:
    exe = shutil.which("agy")
    if exe:
        return exe
    p = Path.home() / "AppData/Local/agy/bin/agy.exe"
    return str(p) if p.exists() else None


def build_prompt(items: list[dict]) -> str:
    lines = []
    for r in items:
        lines.append(json.dumps({
            "id": r["id"],
            "question": r["question"],
            "gold_concepts": " | ".join("/".join(g) for g in r["gold_concepts"]) or "(see reference)",
            "must_not_claim": r["forbidden"],
            "reference_answer": r["reference_answer"],
            "model_answer": r["answer"],
        }, ensure_ascii=False))
    return (
        "You are grading answers from a small closed-book Sri Lankan history QA model.\n"
        "Grade each model_answer against its gold_concepts and reference_answer using this rubric:\n"
        f"{RUBRIC}\n\n"
        "Rules: grade facts only, not style or length. Alternative spellings and equivalent wording are fine. "
        "Do not use any tools and do not read any files; everything you need is below.\n"
        "Reply with ONLY a JSON array (no prose, no markdown fences), one object per item, same order:\n"
        '[{"id": "<id>", "verdict": "CORRECT" | "PARTIAL" | "WRONG", "reason": "<at most 20 words>"}]\n\n'
        f"Items ({len(items)}):\n" + "\n".join(lines) + "\n"
    )


def parse_verdicts(text: str, ids: list[str]) -> dict[str, tuple[str, str]]:
    """Strictly parse a JSON array of verdicts; only well-formed entries for known ids count."""
    if not text:
        return {}
    t = re.sub(r"```(?:json)?", "", text)
    start, end = t.find("["), t.rfind("]")
    if start < 0 or end <= start:
        return {}
    try:
        arr = json.loads(t[start:end + 1])
    except json.JSONDecodeError:
        return {}
    if not isinstance(arr, list):
        return {}
    wanted = set(ids)
    out: dict[str, tuple[str, str]] = {}
    for obj in arr:
        if not isinstance(obj, dict):
            continue
        i, v = obj.get("id"), str(obj.get("verdict", "")).strip().upper()
        if i in wanted and v in VERDICTS and i not in out:
            out[i] = (v, str(obj.get("reason", ""))[:300])
    return out


def classify_error(text: str) -> str:
    if LIMIT_RE.search(text or ""):
        return "limit"
    if AUTH_RE.search(text or ""):
        return "auth"
    return "other"


def run_cli(provider: str, model: str, prompt: str) -> dict:
    """Run one headless CLI call (blocking) and return its reply text. Never raises.

    Shared by the live judge (call_judge) and the data check. ok=False means the call itself
    failed; kind is then limit / auth / timeout / other."""
    t0 = time.time()
    res: dict[str, Any] = {"ok": False, "kind": "other", "error": "", "text": "", "latency_s": 0.0,
                           "resolved_model": model, "raw": ""}
    if provider == "claude":
        exe = resolve_claude()
        if not exe:
            res["error"] = "claude CLI not found on PATH"
            return res
        cmd = [exe, "-p", "--model", model, "--output-format", "json", "--no-session-persistence",
               "--strict-mcp-config", "--disable-slash-commands", "--tools", ""]
        stdin = prompt
    elif provider == "antigravity":
        exe = resolve_agy()
        if not exe:
            res["error"] = "agy CLI not found"
            return res
        cmd = [exe, "--input-format", "stream-json", "--output-format", "stream-json",
               "--model", model, "--mode", "plan"]
        stdin = json.dumps({"event": "user", "message": {"role": "user", "content": prompt}}) + "\n"
    else:
        res["error"] = f"unknown provider {provider}"
        return res

    with tempfile.TemporaryDirectory(prefix="sl_judge_", ignore_cleanup_errors=True) as cwd:
        try:
            p = subprocess.run(cmd, input=stdin.encode("utf-8"), capture_output=True, cwd=cwd,
                               timeout=JUDGE_TIMEOUT_S, creationflags=NO_WINDOW)
        except subprocess.TimeoutExpired:
            res.update(kind="timeout", error=f"timed out after {JUDGE_TIMEOUT_S}s", latency_s=round(time.time() - t0, 1))
            return res
        except OSError as exc:
            res.update(error=f"could not start CLI: {exc}", latency_s=round(time.time() - t0, 1))
            return res
    res["latency_s"] = round(time.time() - t0, 1)
    out = p.stdout.decode("utf-8", "replace")
    err = p.stderr.decode("utf-8", "replace")
    text, failure = "", ""

    if provider == "claude":
        obj = None
        for line in reversed(out.strip().splitlines()):
            try:
                cand = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(cand, dict):
                obj = cand
                break
        if obj is None:
            failure = (err or out or f"exit {p.returncode}").strip()
        else:
            text = str(obj.get("result") or "")
            usage = obj.get("modelUsage") or {}
            if usage:
                res["resolved_model"] = next(iter(usage))
            if obj.get("is_error") or p.returncode != 0:
                failure = (text or err or f"exit {p.returncode}").strip()
    else:
        result = None
        for line in out.splitlines():
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(ev, dict) and ev.get("event") == "result":
                result = ev.get("result") or {}
        if result is None:
            failure = (err or out or f"exit {p.returncode}").strip()
        else:
            text = str(result.get("response") or "")
            if result.get("status") != "SUCCESS":
                failure = (result.get("error") or err or "agy returned an error").strip()

    res["raw"] = text[:2000]
    if failure:
        res["error"] = failure[:500]
        res["kind"] = classify_error(failure)
        return res
    res.update(ok=True, text=text)
    return res


def call_judge(provider: str, model: str, items: list[dict]) -> dict:
    """Run one headless judge call (blocking). Returns a result dict, never raises."""
    res = run_cli(provider, model, build_prompt(items))
    res["verdicts"] = {}
    if not res["ok"]:
        return res
    verdicts = parse_verdicts(res.pop("text"), [r["id"] for r in items])
    if not verdicts:
        res.update(ok=False, kind="parse", error=f"could not parse a JSON verdict array: {res['raw'][:200]!r}")
        return res
    res["verdicts"] = verdicts
    return res


def fetch_agy_models() -> list[dict]:
    exe = resolve_agy()
    if not exe:
        return []
    try:
        p = subprocess.run([exe, "models"], capture_output=True, timeout=60, creationflags=NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired):
        return []
    models = []
    for line in p.stdout.decode("utf-8", "replace").splitlines():
        if "\t" in line:
            mid, name = line.split("\t", 1)
            if mid.strip():
                models.append({"id": mid.strip(), "name": name.strip()})
    return models


# --------------------------------------------------------------------------- hub


DEFAULT_CONFIG = {
    "judge": {
        "provider": "claude",
        "model": "sonnet",
        "fallback_provider": "antigravity",
        "fallback_model": "gemini-helium-medium",
        "enabled": True,
        "sets": list(SETS),
        "batch_size": 10,
    },
    "source": {"kind": "remote", "url": "", "token": "", "path": "", "replay_path": "", "speed": 20},
    "datacheck": {
        "provider": "antigravity",
        "model": "gemini-helium-low",
        "fallback_provider": "claude",
        "fallback_model": "sonnet",
        "batch_size": 8,
        "folder": "",
        "size": dc.DEFAULT_SIZE,
        "seed": dc.DEFAULT_SEED,
        "allocation": "equal",
    },
}


class Hub:
    def __init__(self, judge_enabled: Optional[bool]):
        self.gold = load_gold()
        self.runs: dict[str, RunState] = {}
        self.current: Optional[str] = None
        self.config = json.loads(json.dumps(DEFAULT_CONFIG))
        if CONFIG_PATH.exists():
            try:
                saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
                for section in ("judge", "source", "datacheck"):
                    self.config[section].update(saved.get(section, {}))
                self.config["judge"]["enabled"] = True
            except (json.JSONDecodeError, OSError):
                pass
        if judge_enabled is not None:
            self.config["judge"]["enabled"] = judge_enabled
        self.judge_active = "primary"  # or "fallback"
        self.judge_busy = False
        self.judge_last: dict[str, Any] = {}
        self.judge_log: list[dict] = []
        self.banner: Optional[dict] = None
        self.source: dict[str, Any] = {"kind": None, "detail": "", "state": "idle", "error": "",
                                       "received": 0, "last_ok": None}
        self.source_task: Optional[asyncio.Task] = None
        self.agy_models: list[dict] = []
        if AGY_CACHE.exists():
            try:
                self.agy_models = json.loads(AGY_CACHE.read_text(encoding="utf-8")).get("models", [])
            except (json.JSONDecodeError, OSError):
                pass
        # Data check screen (independent of the live judge above).
        self.dc_data: Optional[dc.DataSet] = None
        self.dc_session: Optional[dc.Session] = None
        self.dc_running = False
        self.dc_busy = False
        self.dc_active = "primary"  # or "fallback"
        self.dc_banner: Optional[dict] = None
        self.dc_last: dict[str, Any] = {}
        self.dc_log: list[dict] = []
        self.dc_fact_bank: Optional[dict[str, dict]] = None
        self._load_saved_runs()

    def _load_saved_runs(self) -> None:
        if not RUNS_DIR.exists():
            return
        dirs = sorted((d for d in RUNS_DIR.iterdir() if (d / "events.jsonl").exists()),
                      key=lambda d: (d / "events.jsonl").stat().st_mtime)
        for d in dirs:
            first = next(iter(load_jsonl(d / "events.jsonl")[:1]), None)
            if first and first.get("run_id"):
                rs = RunState(self, first["run_id"], persist=True)
                rs.preload_events()
                self.runs[rs.run_id] = rs
                self.current = rs.run_id

    def save_config(self) -> None:
        # "enabled" is not saved: judging starts on at every launch unless --no-judge is given.
        cfg = json.loads(json.dumps(self.config))
        cfg["judge"].pop("enabled", None)
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def run(self, run_id: Optional[str] = None) -> Optional[RunState]:
        rid = run_id or self.current
        return self.runs.get(rid) if rid else None

    def set_banner(self, level: str, text: str) -> None:
        self.banner = {"level": level, "text": text, "ts": now_iso()}

    # ---- events
    def handle_event(self, ev: dict, replay: bool = False) -> None:
        rid = ev.get("run_id") or "unknown_run"
        rs = self.runs.get(rid)
        if rs is None:
            events_file = RUNS_DIR / safe_name(rid) / "events.jsonl"
            rs = RunState(self, rid, persist=not (replay and events_file.exists()))
            if not replay:
                rs.preload_events()
            self.runs[rid] = rs
        if rs.ingest(ev):
            self.source["received"] += 1
        self.current = rid

    def begin_replay(self, run_id: str) -> None:
        """A replay starts from an empty view of that run (verdict cache is kept)."""
        old = self.runs.pop(run_id, None)
        if old:
            old.close()

    # ---- judge config
    def active_judge(self) -> tuple[str, str]:
        j = self.config["judge"]
        if self.judge_active == "fallback":
            return j["fallback_provider"], j["fallback_model"]
        return j["provider"], j["model"]

    def dc_judge(self) -> tuple[str, str]:
        c = self.config["datacheck"]
        if self.dc_active == "fallback":
            return c["fallback_provider"], c["fallback_model"]
        return c["provider"], c["model"]


hub: Hub  # set in main()


# --------------------------------------------------------------------------- sources


async def source_file(path: str) -> None:
    p = Path(path)
    pos, buf = 0, b""
    hub.source.update(state="connecting", error="")
    while True:
        try:
            if not p.exists():
                hub.source.update(state="waiting", error=f"waiting for {p.name} to appear")
                await asyncio.sleep(1)
                continue
            size = p.stat().st_size
            if size < pos:
                pos, buf = 0, b""
            if size > pos:
                with p.open("rb") as f:
                    f.seek(pos)
                    chunk = f.read()
                pos += len(chunk)
                buf += chunk
                *lines, buf = buf.split(b"\n")
                for line in lines:
                    _handle_line(line)
            hub.source.update(state="live", error="", last_ok=now_iso())
        except OSError as exc:
            hub.source.update(state="error", error=str(exc))
        await asyncio.sleep(1)


def _handle_line(line: bytes | str, replay: bool = False) -> None:
    if isinstance(line, bytes):
        line = line.decode("utf-8", "replace")
    line = line.strip()
    if not line:
        return
    try:
        ev = json.loads(line)
    except json.JSONDecodeError:
        return
    if isinstance(ev, dict):
        hub.handle_event(ev, replay=replay)


async def source_replay(path: str, speed: float) -> None:
    p = Path(path)
    if not p.exists():
        hub.source.update(state="error", error=f"file not found: {path}")
        return
    events = [e for e in load_jsonl(p) if isinstance(e, dict)]
    events.sort(key=lambda e: e.get("seq") if isinstance(e.get("seq"), int) else 0)
    for rid in {e.get("run_id") or "unknown_run" for e in events}:
        hub.begin_replay(rid)
    hub.source.update(state="replaying", error="", last_ok=now_iso())
    prev_t = None
    for i, ev in enumerate(events):
        t = parse_ts(ev.get("ts"))
        if speed > 0 and prev_t is not None and t is not None:
            await asyncio.sleep(min(max((t - prev_t) / speed, 0), 2.0))
        elif i % 200 == 0:
            await asyncio.sleep(0)
        prev_t = t if t is not None else prev_t
        hub.handle_event(ev, replay=True)
        hub.source["last_ok"] = now_iso()
    hub.source.update(state="ended", error="")


async def source_remote(url: str, token: str) -> None:
    base = url.strip().rstrip("/")
    if base.endswith("/events"):
        base = base[: -len("/events")]
    since = -1
    hub.source.update(state="connecting", error="")
    async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
        while True:
            try:
                r = await client.get(f"{base}/events", params={"since": since, "token": token})
                if r.status_code == 403:
                    hub.source.update(state="error", error="403: token rejected")
                elif r.status_code != 200:
                    hub.source.update(state="error", error=f"HTTP {r.status_code}")
                else:
                    body = r.text.strip()
                    evs: list = []
                    if body.startswith("["):
                        evs = json.loads(body)
                    elif body.startswith("{") and "\n" not in body:
                        obj = json.loads(body)
                        evs = obj.get("events", [obj] if "type" in obj else [])
                    else:
                        for line in body.splitlines():
                            try:
                                evs.append(json.loads(line))
                            except json.JSONDecodeError:
                                pass
                    for ev in evs:
                        if isinstance(ev, dict):
                            hub.handle_event(ev)
                            if isinstance(ev.get("seq"), int):
                                since = max(since, ev["seq"])
                    hub.source.update(state="live", error="", last_ok=now_iso())
            except (httpx.HTTPError, json.JSONDecodeError) as exc:
                hub.source.update(state="error", error=f"{type(exc).__name__}: {exc}"[:200])
            await asyncio.sleep(REMOTE_POLL_S)


async def start_source(kind: str, **kw: Any) -> None:
    await stop_source()
    if kind == "remote":
        coro, detail = source_remote(kw["url"], kw.get("token", "")), kw["url"]
    elif kind == "file":
        coro, detail = source_file(kw["path"]), kw["path"]
    elif kind == "replay":
        coro, detail = source_replay(kw["path"], float(kw.get("speed", 20))), kw["path"]
    else:
        raise HTTPException(400, f"unknown source kind {kind}")
    hub.source.update(kind=kind, detail=detail, state="connecting", error="", received=0, last_ok=None)
    hub.source_task = asyncio.create_task(coro)


async def stop_source() -> None:
    if hub.source_task and not hub.source_task.done():
        hub.source_task.cancel()
        try:
            await hub.source_task
        except (asyncio.CancelledError, Exception):
            pass
    hub.source_task = None
    hub.source.update(state="idle")


# --------------------------------------------------------------------------- judge worker


def _pick_batch(rs: RunState, n: int, sets: list[str]) -> list[str]:
    batch, seen = [], set()
    for k in rs.pending_keys(sets):
        iid = rs.items[k]["id"]
        if iid in seen:
            continue  # ids must be unique inside one batch
        seen.add(iid)
        batch.append(k)
        if len(batch) >= n:
            break
    return batch


async def run_batch(rs: RunState, keys: list[str], provider: str, model: str,
                    allow_split: bool = True, allow_fallback: bool = True) -> dict:
    items = [rs.items[k] for k in keys]
    for k in keys:
        rs.judge_state[k] = "judging"
        rs.touch(k)
    res = await asyncio.to_thread(call_judge, provider, model, items)
    entry = {"ts": now_iso(), "provider": provider, "model": res.get("resolved_model", model), "n": len(keys),
             "ok": res["ok"], "latency_s": res["latency_s"], "error": res.get("error", ""),
             "kind": res.get("kind"), "judged": len(res.get("verdicts", {}))}
    hub.judge_last = entry
    hub.judge_log = (hub.judge_log + [entry])[-50:]

    if res["ok"]:
        got = res["verdicts"]
        for k in keys:
            rec = rs.items[k]
            if rec["id"] in got:
                verdict, reason = got[rec["id"]]
                v = {"id": rec["id"], "verdict": verdict, "reason": reason, "stage": rec["stage"],
                     "set": rec["set"], "model_key": rec["model"], "judge_provider": provider, "judge_model": model,
                     "judge_model_resolved": res.get("resolved_model", model), "latency_s": res["latency_s"],
                     "batch_n": len(keys), "answer_hash": rec["answer_hash"], "ts": now_iso()}
                rs.verdicts[k] = v
                rs.answer_cache[(rec["model"], rec["answer_hash"])] = v
                rs.judge_state[k] = "done"
                rs.save_verdict(v)
            else:
                _fail_item(rs, k)
            rs.touch(k)
        return entry

    kind = res.get("kind")
    if kind in ("limit", "auth") and allow_fallback:
        for k in keys:
            rs.judge_state[k] = "pending"
            rs.touch(k)
        j = hub.config["judge"]
        if hub.judge_active == "primary" and (j["fallback_provider"], j["fallback_model"]) != (provider, model):
            hub.judge_active = "fallback"
            hub.set_banner("warn", f"{provider}/{model}: {kind} error ({res['error'][:120]}). "
                                   f"Switched judging to fallback {j['fallback_provider']}/{j['fallback_model']}.")
        else:
            j["enabled"] = False
            hub.set_banner("error", f"{provider}/{model}: {kind} error ({res['error'][:120]}). "
                                    "Fallback also failed, so judging is paused. Pick another model and resume.")
        return entry

    if allow_split and len(keys) > 1:
        half = max(1, len(keys) // 2)
        for part in (keys[:half], keys[half:]):
            sub = await run_batch(rs, part, provider, model, allow_split=False, allow_fallback=allow_fallback)
            if sub.get("kind") in ("limit", "auth"):
                break
        return entry
    for k in keys:
        _fail_item(rs, k)
        rs.touch(k)
    return entry


def _fail_item(rs: RunState, key: str) -> None:
    rs.attempts[key] = rs.attempts.get(key, 0) + 1
    rs.judge_state[key] = "error" if rs.attempts[key] >= 2 else "pending"


async def judge_loop() -> None:
    while True:
        await asyncio.sleep(1)
        j = hub.config["judge"]
        rs = hub.run()
        if not j["enabled"] or hub.judge_busy or rs is None:
            continue
        keys = _pick_batch(rs, int(j["batch_size"]), j["sets"])
        if not keys:
            continue
        live = hub.source.get("state") in ("live", "replaying")
        oldest = min(rs.queued_at.get(k, 0) for k in keys)
        if len(keys) < int(j["batch_size"]) and live and time.time() - oldest < BATCH_WAIT_S:
            continue
        provider, model = hub.active_judge()
        hub.judge_busy = True
        try:
            await run_batch(rs, keys, provider, model)
        except Exception as exc:  # keep the worker alive whatever happens
            hub.set_banner("error", f"judge worker error: {exc}")
            for k in keys:
                if rs.judge_state.get(k) == "judging":
                    rs.judge_state[k] = "pending"
        finally:
            hub.judge_busy = False


# --------------------------------------------------------------------------- data check worker


def dc_call(provider: str, model: str, items: list[dict], normed: dict) -> dict:
    """One data-check CLI call (blocking): same CLI runner as the live judge, data-check prompt."""
    prompt, keymap = dc.build_prompt(items, normed)
    res = run_cli(provider, model, prompt)
    res["verdicts"] = {}
    if not res["ok"]:
        return res
    verdicts = dc.parse_verdicts(res.pop("text"), keymap)
    if not verdicts:
        res.update(ok=False, kind="parse", error=f"could not parse a JSON verdict array: {res['raw'][:200]!r}")
        return res
    res["verdicts"] = verdicts
    return res


async def dc_run_batch(sess: dc.Session, ids: list[str], provider: str, model: str,
                       allow_split: bool = True) -> dict:
    """Judge one batch; same policy as run_batch: split once on a bad reply, fall back on limit/auth."""
    items = [sess.ds.items[i] for i in ids]
    for i in ids:
        sess.states[i] = "judging"
        sess.touch(i)
    res = await asyncio.to_thread(dc_call, provider, model, items, sess.ds.normed)
    entry = {"ts": now_iso(), "provider": provider, "model": res.get("resolved_model", model), "n": len(ids),
             "ok": res["ok"], "latency_s": res["latency_s"], "error": res.get("error", ""),
             "kind": res.get("kind"), "judged": len(res.get("verdicts", {}))}
    hub.dc_last = entry
    hub.dc_log = (hub.dc_log + [entry])[-50:]
    if res["ok"]:
        got = res["verdicts"]
        for i in ids:
            if i in got:
                sess.record(i, got[i], provider, model, res.get("resolved_model", model), res["latency_s"], len(ids))
            else:
                sess.fail(i)
        return entry
    kind = res.get("kind")
    if kind in ("limit", "auth"):
        for i in ids:
            sess.states[i] = "pending"
            sess.touch(i)
        c = hub.config["datacheck"]
        if hub.dc_active == "primary" and (c["fallback_provider"], c["fallback_model"]) != (provider, model):
            hub.dc_active = "fallback"
            hub.dc_banner = {"level": "warn", "ts": now_iso(), "text":
                             f"{provider}/{model}: {kind} error ({res['error'][:120]}). "
                             f"Switched to fallback {c['fallback_provider']}/{c['fallback_model']}."}
        else:
            hub.dc_running = False
            hub.dc_banner = {"level": "error", "ts": now_iso(), "text":
                             f"{provider}/{model}: {kind} error ({res['error'][:120]}). "
                             "Fallback also failed, so the check stopped. Pick another model and start again."}
        return entry
    if allow_split and len(ids) > 1:
        half = max(1, len(ids) // 2)
        for part in (ids[:half], ids[half:]):
            sub = await dc_run_batch(sess, part, provider, model, allow_split=False)
            if sub.get("kind") in ("limit", "auth"):
                break
        return entry
    for i in ids:
        sess.fail(i)
    return entry


def dc_judge_info() -> dict:
    provider, model = hub.dc_judge()
    return {"provider": provider, "model": model, "active": hub.dc_active}


async def dc_loop() -> None:
    while True:
        await asyncio.sleep(1)
        sess = hub.dc_session
        if not hub.dc_running or hub.dc_busy or sess is None:
            continue
        ids = sess.pending()[: int(hub.config["datacheck"]["batch_size"])]
        if not ids:
            hub.dc_running = False
            sess.save_summary(dc_judge_info())
            continue
        provider, model = hub.dc_judge()
        hub.dc_busy = True
        try:
            await dc_run_batch(sess, ids, provider, model)
        except Exception as exc:  # keep the worker alive whatever happens
            hub.dc_banner = {"level": "error", "ts": now_iso(), "text": f"data check worker error: {exc}"}
            hub.dc_running = False
            for i in ids:
                if sess.states.get(i) == "judging":
                    sess.states[i] = "pending"
                    sess.touch(i)
        finally:
            hub.dc_busy = False
        if sess is hub.dc_session:
            sess.save_summary(dc_judge_info())


async def refresh_agy_models() -> None:
    models = await asyncio.to_thread(fetch_agy_models)
    if models:
        hub.agy_models = models
        AGY_CACHE.write_text(json.dumps({"ts": now_iso(), "models": models}, indent=1), encoding="utf-8")


# --------------------------------------------------------------------------- API


class SourceRequest(BaseModel):
    kind: str
    url: str = ""
    token: str = ""
    path: str = ""
    speed: float = 20


class JudgeConfigRequest(BaseModel):
    provider: Optional[str] = None
    model: Optional[str] = None
    fallback_provider: Optional[str] = None
    fallback_model: Optional[str] = None
    enabled: Optional[bool] = None
    sets: Optional[list[str]] = None
    batch_size: Optional[int] = None


class JudgeOnceRequest(BaseModel):
    n: int = 3
    provider: Optional[str] = None
    model: Optional[str] = None


AUTO_FILE: Optional[str] = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    tasks = [asyncio.create_task(judge_loop()), asyncio.create_task(refresh_agy_models()),
             asyncio.create_task(dc_loop())]
    if AUTO_FILE:
        await start_source("file", path=AUTO_FILE)
    else:
        # Resume the saved live source after a restart (replays are not resumed).
        sc = hub.config["source"]
        if sc.get("kind") == "remote" and sc.get("url"):
            await start_source("remote", url=sc["url"], token=sc.get("token", ""))
        elif sc.get("kind") == "file" and sc.get("path"):
            await start_source("file", path=sc["path"])
    yield
    await stop_source()
    for t in tasks:
        t.cancel()
    for rs in hub.runs.values():
        rs.close()


app = FastAPI(title="SRI-LANKA-GPT V6 Live Trainer", lifespan=lifespan)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/state")
async def api_state(run: Optional[str] = None, model: Optional[str] = None) -> dict:
    rs = hub.run(run)
    j = hub.config["judge"]
    jprovider, jmodel = hub.active_judge()
    info: dict[str, Any] = {
        "runs": list(hub.runs),
        "current": hub.current,
        "source": hub.source,
        "source_config": {k: v for k, v in hub.config["source"].items()},
        "judge": {**j, "active": hub.judge_active, "active_provider": jprovider, "active_model": jmodel,
                  "busy": hub.judge_busy, "last": hub.judge_last},
        "banner": hub.banner,
        "gold_items": len(hub.gold),
        "run": None,
    }
    if rs:
        m = rs.pick_model(model)
        ms = rs.mstatus.get(m or "", {})
        mkeys = [k for k, r in rs.items.items() if r["model"] == m]
        states = [rs.judge_state.get(k) for k in mkeys]
        info["run"] = {
            "run_id": rs.run_id,
            "model_key": m,  # the model this view is about (requested, else active)
            "models": rs.models,
            "active_model": rs.active_model,
            "stage": ms.get("stage"),
            "status_stage": ms.get("status_stage"),
            "status_message": ms.get("status_message", ""),
            "first_ts": rs.first_ts,
            "last_ts": rs.last_ts,
            "n_events": rs.n_events,
            "last_seq": rs.last_seq,
            "rev": rs.rev,
            "n_items": len(mkeys),
            "n_train": len(rs.train_of(m)["train"]),
            "eval_stages": rs.eval_stages_by.get(m or "", []),
            "queue": len(rs.pending_keys(j["sets"], m)),
            "queue_all_models": len(rs.pending_keys(j["sets"])),
            "judging": states.count("judging"),
            "judged": states.count("done"),
            "judge_errors": states.count("error"),
        }
    return info


@app.get("/api/items")
async def api_items(run: Optional[str] = None, since_rev: int = 0, model: Optional[str] = None) -> dict:
    rs = hub.run(run)
    if not rs:
        return {"rev": 0, "items": []}
    m = rs.pick_model(model)
    items = [rs.item_view(r) for r in rs.items.values() if r.get("rev", 0) > since_rev and r["model"] == m]
    return {"rev": rs.rev, "model": m, "items": items}


@app.get("/api/train")
async def api_train(run: Optional[str] = None, since: int = 0, model: Optional[str] = None) -> dict:
    rs = hub.run(run)
    if not rs:
        return {"next": 0, "logs": [], "boundaries": []}
    m = rs.pick_model(model)
    tr = rs.train_of(m)
    return {"model": m, "next": len(tr["train"]), "logs": tr["train"][since:], "boundaries": tr["boundaries"]}


@app.get("/api/scoreboard")
async def api_scoreboard(run: Optional[str] = None, stage: Optional[str] = None, model: Optional[str] = None) -> dict:
    rs = hub.run(run)
    if not rs:
        return {"model": None, "models": [], "active_model": None, "model_summary": [], "stage": None, "stages": [],
                "target_pct": TARGET_PCT, "by_set": [], "by_category": [], "by_pillar": [], "comparison": [],
                "overall": None}
    return rs.scoreboard(stage or None, model or None)


@app.get("/api/models")
async def api_models() -> dict:
    return {"claude": CLAUDE_MODELS, "antigravity": hub.agy_models or AGY_DEFAULT_MODELS,
            "antigravity_live": bool(hub.agy_models)}


@app.post("/api/models/refresh")
async def api_models_refresh() -> dict:
    await refresh_agy_models()
    return await api_models()


@app.get("/api/saved_runs")
async def api_saved_runs() -> list[dict]:
    out = []
    if RUNS_DIR.exists():
        for d in sorted(RUNS_DIR.iterdir()):
            f = d / "events.jsonl"
            if f.exists():
                out.append({"name": d.name, "path": str(f), "bytes": f.stat().st_size,
                            "modified": datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds")})
    return out


@app.post("/api/source")
async def api_source(req: SourceRequest) -> dict:
    if req.kind == "remote" and not req.url:
        raise HTTPException(400, "url is required")
    if req.kind in ("file", "replay") and not req.path:
        raise HTTPException(400, "path is required")
    sc = hub.config["source"]
    sc["kind"] = req.kind
    if req.kind == "remote":
        sc.update(url=req.url, token=req.token)
    elif req.kind == "file":
        sc["path"] = req.path
    else:
        sc.update(replay_path=req.path, speed=req.speed)
    hub.save_config()
    await start_source(req.kind, url=req.url, token=req.token, path=req.path, speed=req.speed)
    return {"ok": True, "source": hub.source}


@app.post("/api/source/stop")
async def api_source_stop() -> dict:
    await stop_source()
    return {"ok": True}


@app.post("/api/judge/config")
async def api_judge_config(req: JudgeConfigRequest) -> dict:
    j = hub.config["judge"]
    was_enabled = bool(j["enabled"])
    changed_primary = False
    for field in ("provider", "model", "fallback_provider", "fallback_model", "enabled", "sets", "batch_size"):
        val = getattr(req, field)
        if val is None:
            continue
        if field in ("provider", "model") and val != j[field]:
            changed_primary = True
        if field == "batch_size":
            val = max(1, min(int(val), 25))
        if field == "sets":
            val = [s for s in val if s in SETS]
        j[field] = val
    if changed_primary or (req.enabled and not was_enabled):
        hub.judge_active = "primary"
    hub.save_config()
    return {"ok": True, "judge": j, "active": hub.judge_active}


@app.post("/api/judge/use_primary")
async def api_judge_use_primary() -> dict:
    hub.judge_active = "primary"
    return {"ok": True}


@app.post("/api/judge/once")
async def api_judge_once(req: JudgeOnceRequest) -> dict:
    """Judge the next n pending items right now (even while judging is paused)."""
    rs = hub.run()
    if rs is None:
        raise HTTPException(400, "no run loaded")
    if hub.judge_busy:
        raise HTTPException(409, "judge is busy, try again in a moment")
    keys = _pick_batch(rs, max(1, min(req.n, 25)), list(SETS))
    if not keys:
        return {"ok": True, "judged": 0, "note": "nothing pending"}
    provider, model = hub.active_judge()
    provider, model = req.provider or provider, req.model or model
    hub.judge_busy = True
    try:
        entry = await run_batch(rs, keys, provider, model, allow_fallback=req.provider is None)
    finally:
        hub.judge_busy = False
    return {"ok": entry["ok"], "entry": entry,
            "verdicts": [rs.item_view(rs.items[k]) | {"question": None, "answer": None} for k in keys]}


@app.post("/api/judge/retry_errors")
async def api_judge_retry_errors() -> dict:
    rs = hub.run()
    n = 0
    if rs:
        for k, s in rs.judge_state.items():
            if s == "error":
                rs.judge_state[k] = "pending"
                rs.attempts[k] = 0
                rs.touch(k)
                n += 1
    return {"ok": True, "requeued": n}


@app.post("/api/banner/dismiss")
async def api_banner_dismiss() -> dict:
    hub.banner = None
    return {"ok": True}


@app.get("/api/judge/log")
async def api_judge_log() -> list[dict]:
    return hub.judge_log


# --------------------------------------------------------------------------- data check API


class DcLoadRequest(BaseModel):
    folder: str


class DcSampleRequest(BaseModel):
    size: int = dc.DEFAULT_SIZE
    seed: int = dc.DEFAULT_SEED
    allocation: str = "equal"


class DcConfigRequest(BaseModel):
    provider: Optional[str] = None
    model: Optional[str] = None
    fallback_provider: Optional[str] = None
    fallback_model: Optional[str] = None
    batch_size: Optional[int] = None


def _dc_sample_info(sess: Optional[dc.Session]) -> Optional[dict]:
    if not sess:
        return None
    return {"dir": str(sess.dir), "name": sess.dir.name, "seed": sess.seed, "size": sess.size,
            "allocation": sess.mode, "per_kind": sess.alloc, "n": len(sess.ids), "resumed": sess.resumed,
            "rev": sess.rev, "key": sess.key, "sid": sess.sid}


@app.get("/api/dc/state")
async def api_dc_state(since_rev: int = 0) -> dict:
    sess = hub.dc_session
    provider, model = hub.dc_judge()
    default_folder = str(DC_DEFAULT_FOLDER) if DC_DEFAULT_FOLDER.is_dir() else ""
    out: dict[str, Any] = {
        "config": hub.config["datacheck"],
        "default_folder": default_folder,
        "data": hub.dc_data.counts() if hub.dc_data else None,
        "sample": _dc_sample_info(sess),
        "running": hub.dc_running, "busy": hub.dc_busy,
        "judge": {"active": hub.dc_active, "provider": provider, "model": model, "last": hub.dc_last},
        "banner": hub.dc_banner,
        "summary": sess.summary() if sess else None,
        "rev": sess.rev if sess else 0,
        "items": [],
    }
    if sess:
        out["items"] = [sess.item_view(i) for i in sess.ids if sess.item_rev.get(i, 0) > since_rev]
    return out


@app.post("/api/dc/load")
async def api_dc_load(req: DcLoadRequest) -> dict:
    if hub.dc_running or hub.dc_busy:
        raise HTTPException(409, "stop the running check first")
    try:
        folder = dc.resolve_folder(req.folder)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    if hub.dc_fact_bank is None:
        hub.dc_fact_bank = await asyncio.to_thread(dc.load_fact_bank, FACT_BANK)
    data = await asyncio.to_thread(dc.DataSet, folder, hub.dc_fact_bank)
    hub.dc_data = data
    hub.dc_session = None
    hub.config["datacheck"]["folder"] = str(folder)
    hub.save_config()
    return {"ok": True, "data": data.counts()}


@app.post("/api/dc/sample")
async def api_dc_sample(req: DcSampleRequest) -> dict:
    if hub.dc_running or hub.dc_busy:
        raise HTTPException(409, "stop the running check first")
    if hub.dc_data is None:
        raise HTTPException(400, "load a data folder first")
    size = max(1, min(int(req.size), dc.MAX_SIZE))
    mode = req.allocation if req.allocation in ("equal", "proportional") else "equal"
    ids, alloc = dc.draw_sample(hub.dc_data, size, int(req.seed), mode)
    if not ids:
        raise HTTPException(400, "nothing to sample: no items with source facts (is normalize.jsonl there?)")
    sess = await asyncio.to_thread(dc.Session, RUNS_DIR, hub.dc_data, ids, alloc, int(req.seed), size, mode)
    hub.dc_session = sess
    hub.dc_banner = None
    c = hub.config["datacheck"]
    c.update(size=size, seed=int(req.seed), allocation=mode)
    hub.save_config()
    return {"ok": True, "sample": _dc_sample_info(sess)}


@app.post("/api/dc/config")
async def api_dc_config(req: DcConfigRequest) -> dict:
    c = hub.config["datacheck"]
    changed_primary = False
    for field in ("provider", "model", "fallback_provider", "fallback_model", "batch_size"):
        val = getattr(req, field)
        if val is None:
            continue
        if field in ("provider", "fallback_provider") and val not in ("claude", "antigravity"):
            raise HTTPException(400, f"unknown provider {val}")
        if field in ("provider", "model") and val != c[field]:
            changed_primary = True
        if field == "batch_size":
            val = max(1, min(int(val), 25))
        c[field] = val
    if changed_primary:
        hub.dc_active = "primary"
    hub.save_config()
    return {"ok": True, "config": c, "active": hub.dc_active}


@app.post("/api/dc/start")
async def api_dc_start() -> dict:
    sess = hub.dc_session
    if sess is None:
        raise HTTPException(400, "draw a sample first")
    if not sess.pending():
        return {"ok": True, "note": "every item in this sample is already judged (or failed twice: retry errors)"}
    hub.dc_running = True
    hub.dc_active = "primary"
    hub.dc_banner = None
    return {"ok": True, "pending": len(sess.pending())}


@app.post("/api/dc/stop")
async def api_dc_stop() -> dict:
    hub.dc_running = False  # a call already in flight finishes and is saved
    return {"ok": True, "busy": hub.dc_busy}


@app.post("/api/dc/use_primary")
async def api_dc_use_primary() -> dict:
    hub.dc_active = "primary"
    return {"ok": True}


@app.post("/api/dc/retry_errors")
async def api_dc_retry_errors() -> dict:
    sess = hub.dc_session
    n = 0
    if sess:
        for i, st in sess.states.items():
            if st == "error":
                sess.states[i] = "pending"
                sess.attempts[i] = 0
                sess.touch(i)
                n += 1
    return {"ok": True, "requeued": n}


@app.post("/api/dc/export_failed")
async def api_dc_export_failed() -> dict:
    sess = hub.dc_session
    if sess is None:
        raise HTTPException(400, "no sample loaded")
    path, n = sess.export_failed()
    sess.save_summary(dc_judge_info())
    return {"ok": True, "path": str(path), "n": n}


@app.get("/api/dc/sessions")
async def api_dc_sessions() -> list[dict]:
    return dc.list_sessions(RUNS_DIR)


@app.post("/api/dc/banner/dismiss")
async def api_dc_banner_dismiss() -> dict:
    hub.dc_banner = None
    return {"ok": True}


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def main() -> None:
    global hub, AUTO_FILE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7862)
    ap.add_argument("--no-judge", action="store_true", help="start with live judging paused")
    ap.add_argument("--file", help="start tailing this local events.jsonl right away")
    args = ap.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        ap.error("the dashboard only binds to this computer (127.0.0.1): it runs local CLIs and reads local folders")
    hub = Hub(judge_enabled=False if args.no_judge else None)
    AUTO_FILE = args.file
    print(f"V6 live trainer dashboard: http://{args.host}:{args.port}  (gold items: {len(hub.gold)})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
