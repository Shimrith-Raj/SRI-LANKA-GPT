#!/usr/bin/env python3
"""Write a realistic fake V6 run to a local events.jsonl, at a realistic pace.

Stages: setup -> cpt (train logs) -> sft (train logs with eval_loss) -> eval of
checkpoint `sft_epoch2` -> rpo (train logs) -> eval of checkpoint `rpo` -> done.
Each eval scores the same 30 v1/v2 questions (60 eval_items in all). Answers
are real model answers from the V5 reports: qwen3-1.7b for `sft_epoch2` and
qwen3-4b (eval_full_qwen3-4b_v5.json) for `rpo`, so the second stage looks
better. keyword_pass / concept_rate come from scripts/grading.py.

  python dashboard/make_fake_run.py                       # ~2 minutes
  python dashboard/make_fake_run.py --pace 0.2            # ~25 seconds
  python dashboard/make_fake_run.py --pace 0              # instant
Then point the dashboard's "Local file" source at the printed path.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
from grading import score_answer  # noqa: E402

REPORT_4B = ROOT / "data/eval/reports/eval_full_qwen3-4b_v5.json"
REPORT_17B = ROOT / "data/eval/reports/eval_full_qwen3-1.7b_v5.json"
GOLD_FILES = [ROOT / "data/eval/sri_lanka_eval.jsonl", ROOT / "data/eval/sri_lanka_eval_v2.jsonl"]


def set_of(item_id: str) -> str:
    return "v2" if item_id.startswith("eval_v2__") else "v1"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="events file (default dashboard/fake_live/<run_id>/events.jsonl)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--n-items", type=int, default=30, help="questions per eval stage (2 stages)")
    ap.add_argument("--pace", type=float, default=1.0, help="delay multiplier; 0 = instant")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    run_id = args.run_id or "fake_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else HERE / "fake_live" / run_id / "events.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("", encoding="utf-8")

    gold = {}
    for p in GOLD_FILES:
        for line in p.open(encoding="utf-8"):
            if line.strip():
                it = json.loads(line)
                gold[it["id"]] = it
    ans4 = {r["id"]: r["answer"] for r in json.loads(REPORT_4B.read_text(encoding="utf-8"))["items"]}
    ans17 = {}
    if REPORT_17B.exists():
        ans17 = {r["id"]: r["answer"] for r in json.loads(REPORT_17B.read_text(encoding="utf-8"))["items"]}
    ids = [i for i in ans4 if i in gold]
    v1 = [i for i in ids if set_of(i) == "v1"]
    v2 = [i for i in ids if set_of(i) == "v2"]
    n_v1 = max(1, args.n_items // 3)
    chosen = rng.sample(v1, min(n_v1, len(v1))) + rng.sample(v2, min(args.n_items - n_v1, len(v2)))

    seq = 0
    fh = out.open("a", encoding="utf-8")

    def emit(etype: str, delay: float = 0.0, **fields) -> None:
        nonlocal seq
        if args.pace > 0 and delay > 0:
            time.sleep(delay * args.pace)
        seq += 1
        ev = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "run_id": run_id,
              "model_key": "qwen3-4b", "seq": seq, "type": etype, **fields}
        fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
        fh.flush()

    def train(stage: str, max_steps: int, start_loss: float, end_loss: float, every: int,
              epochs: float, eval_every: int = 0, lr0: float = 2e-4) -> None:
        emit("status", 1.0, stage=stage, message=f"{stage.upper()}: training {max_steps} steps")
        for step in range(every, max_steps + 1, every):
            frac = step / max_steps
            loss = end_loss + (start_loss - end_loss) * math.exp(-3.2 * frac) + rng.gauss(0, 0.03)
            lr = lr0 * 0.5 * (1 + math.cos(math.pi * frac))
            extra = {}
            if eval_every and step % eval_every == 0:
                extra["eval_loss"] = round(loss + 0.08 + 0.05 * frac + rng.gauss(0, 0.015), 4)
            emit("train_log", 0.6, stage=stage, step=step, max_steps=max_steps,
                 epoch=round(epochs * frac, 3), loss=round(loss, 4), lr=round(lr, 8), **extra)

    def evaluate(stage: str, answers: dict[str, str]) -> None:
        emit("status", 1.0, stage="eval", message=f"Scoring checkpoint {stage} on {len(chosen)} questions")
        per_set: dict[str, list[dict]] = {}
        for item_id in chosen:
            answer = answers.get(item_id) or ans4[item_id]
            sc = score_answer(gold[item_id], answer)
            s = set_of(item_id)
            per_set.setdefault(s, []).append(sc)
            emit("eval_item", 1.2, stage=stage, set=s, id=item_id, question=gold[item_id]["question"],
                 answer=answer, keyword_pass=bool(sc["strict_pass"]), concept_rate=round(sc["concept_rate"], 3),
                 n_words=len(answer.split()))
        for s, scores in per_set.items():
            passed = sum(1 for x in scores if x["strict_pass"])
            emit("stage_result", 0.3, stage=stage, set=s, passed=passed, total=len(scores),
                 strict_pct=round(100 * passed / len(scores), 1),
                 concept_pct=round(100 * sum(x["concept_rate"] for x in scores) / len(scores), 1),
                 winner=stage == "rpo")

    print(f"Writing fake run {run_id} to:\n  {out}", flush=True)
    emit("status", 0, stage="setup", message="Loading qwen3-4b in 4-bit, attaching LoRA r=64")
    train("cpt", 120, 2.45, 1.55, every=5, epochs=1.0, lr0=1e-4)
    train("sft", 90, 1.35, 0.62, every=5, epochs=2.0, eval_every=15)
    evaluate("sft_epoch2", ans17)
    train("rpo", 60, 0.69, 0.41, every=5, epochs=1.0, lr0=5e-6)
    evaluate("rpo", ans4)
    emit("status", 1.0, stage="done", message="Run finished; winner checkpoint: rpo")
    fh.close()
    print(f"Done: {seq} events.", flush=True)


if __name__ == "__main__":
    main()
