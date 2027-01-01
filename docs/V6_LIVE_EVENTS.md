# V6 live events protocol (trainer → dashboard)

The trainer appends one JSON object per line to `events.jsonl`, flushing after each write:
- Colab: `/content/drive/MyDrive/SRI-LANKA-GPT-V6/live/<run_id>/events.jsonl`
- Local runs: `outputs/live/<run_id>/events.jsonl`

Every event has `ts` (ISO time), `run_id`, `model_key` (`qwen3-1.7b` | `qwen3-4b`), `seq` (an integer that increases within the run) and `type`.

| type | extra fields |
| :--- | :--- |
| `status` | `stage` (`setup`, `cpt`, `sft`, `rpo`, `grpo`, `eval`, `done`, `error`), `message` |
| `train_log` | `stage`, `step`, `max_steps`, `epoch`, `loss`, `lr`, optional `eval_loss` |
| `eval_item` | `stage` (which checkpoint is being scored, e.g. `sft_epoch2`, `rpo`, `final`), `set` (`dev80`, `v1`, `v2`, `v3`), `id`, `question`, `answer`, `keyword_pass` (bool), `concept_rate`, `n_words` |
| `stage_result` | `stage`, `set`, `passed`, `total`, `strict_pct`, `concept_pct`, optional `winner` (bool) |

Gold answers are not in the stream. The dashboard looks items up by `id` in the local `data/eval/*.jsonl` and `data/sft/sri_lanka_dev_qa.jsonl` files.

Serving from Colab: a small read-only HTTP server on port 8765 serves `GET /events?since=<seq>&token=<t>`, returning JSON lines with `seq > since`, and `GET /health`. It is exposed through a `cloudflared tunnel --url http://localhost:8765` quick tunnel. The notebook prints `DASHBOARD URL: https://<random>.trycloudflare.com  TOKEN: <t>`. Requests without the right token get a 403.

## Dashboard (consumer)

`dashboard/server.py` (port 7862, see `dashboard/README.md`) reads this stream from the Colab URL, a local file or a replay. Notes for the trainer side:
- The first poll sends `since=-1`, so `seq` may start at 0 or 1. The dashboard drops any `seq` it has already seen, so repeating or overlapping pages is harmless.
- `/events` may return JSON lines (preferred), a JSON array, or `{"events": [...]}`. It may also cap a page, since the dashboard asks again from the highest `seq` it received.
- `eval_item.set` should be one of `dev80`, `v1`, `v2`, `v3`. If it is missing, the dashboard works the set out from the id prefix (`dev_`, `eval__`, `eval_v2__`, `eval_v3__`).
- Verdicts are keyed by (`stage`, `id`), so the same question scored at two checkpoints is judged separately, unless the answer text is identical.
