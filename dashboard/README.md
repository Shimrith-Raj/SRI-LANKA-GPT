# V6 live trainer dashboard

A local page you keep open while Colab trains. It shows the loss curve, every test question with the model's answer, and a live verdict (CORRECT / PARTIAL / WRONG) from your own Claude or Antigravity subscription. It uses the headless CLIs, so no API keys are needed. The events it reads are described in `docs/V6_LIVE_EVENTS.md`.

## Start it

```powershell
cd "C:\Users\Studio RedPix\Desktop\Sri Lankan History Model V2"
python dashboard/server.py            # open http://127.0.0.1:7862
python dashboard/server.py --no-judge # start with judging paused
```

It needs `fastapi`, `uvicorn` and `httpx`, which are already installed for the Studio UI (`app.py`, port 7861). The two can run side by side.

## Connect a run

Use the **Source** card on the left.

- **Colab URL.** The notebook prints `DASHBOARD URL: https://<random>.trycloudflare.com  TOKEN: <t>`. Paste the URL and the token, then click **Connect**. The dashboard polls `GET <url>/events?since=<seq>&token=<t>` every 3 seconds. If the status chip shows `403: token rejected`, the token is wrong. A quick tunnel's URL changes every time the notebook restarts it, so paste the new one.
- **Local file.** Paste the path to an `events.jsonl`, for example `outputs\live\<run_id>\events.jsonl`, and the dashboard tails it. It is fine to connect before the file exists.
- **Replay.** Pick a saved run, or paste any events file, and choose a speed from 5x to instant.

Every event received is saved to `dashboard/runs/<run_id>/events.jsonl` and every verdict to `dashboard/runs/<run_id>/verdicts.jsonl`. If you restart the server it reloads these files, so it doesn't count events twice or judge an answer again. When an identical answer to the same question shows up at a later stage, the earlier verdict is reused without another call.

To try it without Colab:

```powershell
python dashboard/make_fake_run.py --pace 0.3   # writes dashboard/fake_live/<run_id>/events.jsonl
```

Then point **Local file** at the path it prints. The saved `fake_test_run` can also be picked under **Replay**.

## Live judge

- **Provider and model** can be changed at any time:
  - `claude` runs `claude -p --model <sonnet|haiku|opus> --output-format json` on your Claude subscription. Sonnet is the default live judge.
  - `antigravity` runs `agy ... --model <id> --mode plan` on your Antigravity (Google) subscription. The model list comes from `agy models` (Gemini Helium, Carbon, Neon, Hydrogen, and Claude 5.5 through Antigravity). Click **↻ models** to refresh it. `gemini-helium-*` is the efficient grader.
- **Fallback.** If a call fails with a usage-limit or login error, the dashboard switches to the fallback provider and model and shows a yellow banner. **Back to primary** returns to your main choice. If the fallback fails the same way, judging pauses and the banner turns red.
- **Batching.** Each call grades up to *Batch size* answers (default 10), because every headless call costs 15–20 seconds of start-up. While a run is live, the dashboard waits up to 15 seconds for a batch to fill. If a reply can't be parsed, the batch is retried once as two halves. An item that fails twice shows **judge error**; click **Retry errors** to queue it again.
- **Pause / Resume** stops or restarts automatic judging. **Judge next batch** grades one batch right away, even while paused.
- **Judge only** limits automatic judging to the ticked sets (dev80 / v1 / v2 / v3), which saves usage.
- Each CLI runs in an empty temporary folder, so it loads no project files. Claude runs with `--tools ""` (no tools), `--strict-mcp-config`, `--disable-slash-commands` and `--no-session-persistence`. The prompt goes in on stdin: plain text for `claude`, and a stream-json message for `agy`. Each call times out after 180 seconds.

The rubric is the one in `scripts/judge_eval.py`. The headline metric is **fully correct**, the share of judged answers that got CORRECT. PARTIAL and WRONG count as fails.

## What the page shows

- **Header:** the run (switchable), model, stage, the trainer's latest status message, source state, the active judge and the queue length.
- **Loss:** training loss per step, with the stages laid end to end and dashed stage boundaries. Pink dots are `eval_loss`.
- **Scoreboard:** fully correct % (judge) and keyword pass % for one eval stage, broken down by set, category or pillar, against a 90% target line.
- **Stage comparison:** for each checkpoint, the judge's fully correct % next to the keyword strict % from `stage_result`. The winning checkpoint is marked with ★.
- **Live feed:** newest first. Each card shows the question, the model's answer, the gold concepts and reference answer, a keyword pass/miss badge, the judge's verdict and reason, and the word count. You can filter by stage, set, verdict, pillar, keyword miss or "judge ≠ keyword", and search.

## Data check

The **Data check** tab (or `http://127.0.0.1:7862/#datacheck`) gets a second model to check a random sample of the teacher-generated V6 data against its source facts. The teacher (Qwen3-30B) both wrote and self-verified that data, so this is the independent check.

1. **Data folder.** Paste the folder that `scripts/colab_datagen_v6.py` writes (default `outputs/datagen_v6_out` if it exists) and click **Load**. It shows the items per kind and how many have source facts. Only `normalize.jsonl`, `rewrite.jsonl`, `pairs.jsonl`, `short_sft.jsonl`, `false_premise.jsonl` and `verify.jsonl` are read, and any of them may be missing. `data/facts/fact_bank.jsonl` is shown on each card as extra context, but it is not given to the checker.
2. **Sample.** Choose a size (default 60) and a seed (default 6, so the same sample comes back), and whether to split the sample equally across kinds or in proportion to the data. Click **Draw sample**. Only items whose facts are all in `normalize.jsonl` are sampled.
3. **Checker.** The default is Antigravity `gemini-helium-low`, with Claude `sonnet` as the fallback. It uses the same CLI runner, model lists, limit/login fallback and split-on-bad-reply retry as the live judge. Each call checks *Batch size* items (default 8). **Start** runs the whole sample. **Stop** lets the call in progress finish and keeps its result.

Each item gets PASS or FAIL with a one-line reason. On FAIL it also gets one failure type: `unsupported_claim`, `wrong_fact`, `contradicts_source`, `wrong_entity_swap`, `does_not_answer`, `premise_not_corrected` or `other`. The rubric is the generator's own verify rubric: every factual claim must be supported by the listed atomic facts. The generated text goes into the prompt inside nonce-marked blocks, with an instruction to ignore any instructions inside them. Item ids are replaced by `i1`, `i2` and so on.

The summary shows:

- the pass rate overall and per kind, with 95% Wilson intervals
- failure-type counts
- teacher-versus-judge agreement and Cohen's kappa (when `verify.jsonl` exists)
- a projected pass rate and failing-item count for the whole folder. Each kind is weighted by its share of the folder, and the Wilson interval uses the effective sample size. A second projection counts only the items the teacher kept (verify PASS), which is what training will use.

Each sample is saved in `dashboard/runs/datacheck_<timestamp>/`, which holds `sample.json`, `verdicts.jsonl` and `summary.json`. **Export failed ids** writes `failed_ids.txt`, one id per line, so the assembler can drop those ids later. Drawing the same sample again (same folder, size, seed and split) reopens that folder and skips the ids already judged. **Or reopen a previous check** does the same from a list.

## Files

| file | what |
| :--- | :--- |
| `server.py` | FastAPI server: sources, judge worker, data-check worker and API |
| `datacheck.py` | data check logic: load a datagen folder, sample, prompt, parse, stats, saved sessions |
| `static/` | the page (`index.html`, `app.js`, `datacheck.js`, `style.css`); vanilla JS with Chart.js from a CDN |
| `make_fake_run.py` | writes a realistic fake run with real V5 answers |
| `runs/<run_id>/` | saved events and verdicts (git-ignored) |
| `runs/datacheck_<timestamp>/` | saved data-check samples, verdicts, summaries and failed ids (git-ignored) |
| `config.json` | your last provider, model and source choices (git-ignored) |
