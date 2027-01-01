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

## Files

| file | what |
| :--- | :--- |
| `server.py` | FastAPI server: sources, judge worker and API |
| `static/` | the page (`index.html`, `app.js`, `style.css`); vanilla JS with Chart.js from a CDN |
| `make_fake_run.py` | writes a realistic fake run with real V5 answers |
| `runs/<run_id>/` | saved events and verdicts (git-ignored) |
| `config.json` | your last provider, model and source choices (git-ignored) |
