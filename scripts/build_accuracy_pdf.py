#!/usr/bin/env python3
"""Build the SRI-LANKA-GPT V2 -> V6 accuracy report.

V6 figures are counted from the training run's events.jsonl and verdicts.jsonl.

Writes reports/accuracy_v2_v6.html and reports/ACCURACY_REPORT_V2_TO_V6.pdf.
V2-V5 scores are read from data/eval/reports/*.json. A few older figures are
typed in below; the report's appendix lists the data sources.

PDF engine: WeasyPrint if its native libraries (Pango/GObject) load, otherwise
headless Microsoft Edge or Google Chrome.

    python scripts/build_accuracy_pdf.py
"""
from __future__ import annotations

import base64
import html
import io
import json
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "data" / "eval" / "reports"
OUT = ROOT / "reports"
HTML_PATH = OUT / "accuracy_v2_v6.html"
PDF_PATH = OUT / "ACCURACY_REPORT_V2_TO_V6.pdf"

C4B, C17, C15, INK, GRID, TARGET = "#2a6fb0", "#d9742f", "#8d8d88", "#1d2733", "#e3e5e8", "#b3261e"


def load(name: str):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


three = load("eval_3way_200_qwen_v1_v2.json")["models"]
colab_v2 = load("colab_eval_summary_v2.json")
v3 = load("eval_summary_v3_both.json")
v4 = load("eval_summary_v4_both.json")
v5 = load("eval_summary_v5_both.json")
rescore = load("rescore_v5_grading_v6.json")["models"]
judged = {m: load(f"judged_qwen3-{m}_v5.json") for m in ("4b", "1.7b")}
dc = json.loads(
    (ROOT / "dashboard/runs/datacheck_20270101_230004/summary.json").read_text(encoding="utf-8")
)


# ---------------------------------------------------------------- V6 run data
RUN = ROOT / "dashboard/runs/v6_20270101_203602"


def jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


events = jsonl(RUN / "events.jsonl")
items = [e for e in events if e["type"] == "eval_item"]
verdicts = {  # lines without a model_key belong to the 1.7B
    (v.get("model_key", "qwen3-1.7b"), v["stage"], v["set"], v["id"]): v["verdict"]
    for v in jsonl(RUN / "verdicts.jsonl")
}
gold = {q["id"]: q for q in jsonl(ROOT / "data/eval/sri_lanka_eval_v3.jsonl")}
MODELS = (("4B", "qwen3-4b"), ("1.7B", "qwen3-1.7b"))
WIN = {
    e["model_key"]: e["stage"]
    for e in events
    if e["type"] == "stage_result" and e.get("winner")
}


def verdict(e):
    return verdicts[(e["model_key"], e["stage"], e["set"], e["id"])]


def pick(model, stage=None, sets=None, **want):
    """Eval items for one model; want filters on eval v3 category or pillar."""
    stage = stage or WIN[model]
    return [
        e for e in items
        if e["model_key"] == model and e["stage"] == stage and (sets is None or e["set"] in sets)
        and all(gold[e["id"]][k] == v for k, v in want.items())
    ]


def tally(rows):
    c = Counter(verdict(e) for e in rows)
    n = len(rows)
    return {
        "n": n, "c": c["CORRECT"], "p": c["PARTIAL"], "w": c["WRONG"],
        "kw": sum(e["keyword_pass"] for e in rows),
        "pct": int(1000 * c["CORRECT"] / n + 0.5) / 10,  # halves round up
        "kw_pct": round(100 * sum(e["keyword_pass"] for e in rows) / n, 1),
    }


def cf(t):
    return f'{t["c"]}/{t["n"]} ({t["pct"]:.1f}%)'


OLD = {m: tally(pick(m, sets=("v1", "v2"))) for _, m in MODELS}
FRESH = {m: tally(pick(m, "final", ("v3",))) for _, m in MODELS}


def comb(entry):
    e = entry["eval_200"]
    return e.get("combined_200") or e.get("combined")


base = three["qwen_base"]["summary"]["combined_200"]
s_v1 = three["v1_round4"]["summary"]["combined_200"]
s_v2 = three["v2_instruct_r64_dpo"]["summary"]
s_v3_17, s_v3_4 = v3["v3_qwen3_1.7b"], v3["v3_qwen3_4b"]
s_v4_17, s_v4_4 = v4["v4_qwen3_1.7b"], v4["v4_qwen3_4b_2507"]
s_v5_17, s_v5_4 = v5["v5_qwen3_1.7b"], v5["v5_qwen3_4b_2507"]


def pct(p, t):
    return 100.0 * p / t


# ---------------------------------------------------------------- charts
plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.edgecolor": "#9aa0a6",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "path",
    }
)


def img(fig, alt):
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    data = base64.b64encode(buf.getvalue()).decode()
    return f'<img class="chart" alt="{alt}" src="data:image/svg+xml;base64,{data}">'


def value_axis(ax, label):
    ax.set_ylim(0, 104)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel(label)
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def target_line(ax, x):
    ax.axhline(90, color=TARGET, lw=1.2, ls="--")
    ax.text(ax.get_xlim()[0] + 0.05, 91.5, "90% target", color=TARGET, fontsize=8, ha="left")


def label_bars(ax, bars, vals):
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:g}", ha="center", va="bottom", fontsize=8)


def chart_versions():
    fig, ax = plt.subplots(figsize=(7.0, 2.75))
    w = 0.36
    v2 = s_v2["combined_200"]["strict_pass_pct"]
    b = ax.bar([0], [v2], w, color=C15, label="1.5B (Qwen2.5)")
    label_bars(ax, b, [v2])
    for vals, off, col, name in (
        ([comb(s_v3_17), comb(s_v4_17), comb(s_v5_17)], -w / 2, C17, "1.7B (Qwen3)"),
        ([comb(s_v3_4), comb(s_v4_4), comb(s_v5_4)], w / 2, C4B, "4B (Qwen3)"),
    ):
        ys = [v["strict_pass_pct"] for v in vals]
        b = ax.bar([i + off for i in (1, 2, 3)], ys, w, color=col, label=name)
        label_bars(ax, b, ys)
    for off, col, m in ((-w / 2, C17, "qwen3-1.7b"), (w / 2, C4B, "qwen3-4b")):
        b = ax.bar([4 + off], [OLD[m]["kw_pct"]], w, color=col, hatch="///", edgecolor="white", linewidth=0)
        label_bars(ax, b, [OLD[m]["kw_pct"]])
    value_axis(ax, "Keyword score (%)")
    ax.set_xticks(range(5), ["V2", "V3", "V4", "V5", "V6*"])
    ax.set_xlabel("Model version (the original 200 questions). *V6 uses a corrected keyword grader")
    target_line(ax, -0.4)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    return img(fig, "Keyword strict pass by version and model size")


def chart_judged():
    fig, ax = plt.subplots(figsize=(7.0, 2.45))
    w = 0.36
    for name, m, off, col in (("1.7B", "qwen3-1.7b", -w / 2, C17), ("4B", "qwen3-4b", w / 2, C4B)):
        ys = [judged[name.lower()]["judged_pct"], OLD[m]["pct"], FRESH[m]["pct"]]
        b = ax.bar([i + off for i in range(3)], ys, w, color=col, label=name)
        label_bars(ax, b, ys)
    value_axis(ax, "Fully correct, AI judged (%)")
    ax.set_xticks(range(3), ["V5, original 200", "V6, original 200", "V6, fresh 200\n(the real test)"])
    ax.set_xlabel("Version and question set")
    target_line(ax, -0.4)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    return img(fig, "Fully correct: V5 and V6 on old questions, V6 on fresh questions")


def chart_graders():
    fig, ax = plt.subplots(figsize=(7.0, 2.45))
    w = 0.36
    names = ["First keyword\ngrader", "Corrected keyword\ngrader", "AI judge:\nfully correct"]
    for m, off, col, s in (("1.7b", -w / 2, C17, s_v5_17), ("4b", w / 2, C4B, s_v5_4)):
        r = rescore[f"qwen3-{m}"]["eval_200"]
        ys = [
            comb(s)["strict_pass_pct"],
            round(pct(r["new_passed"], r["total"]), 1),
            judged[m]["judged_pct"],
        ]
        b = ax.bar([i + off for i in range(3)], ys, w, color=col, label=f"V5 {m.upper()}")
        label_bars(ax, b, ys)
    value_axis(ax, "Score on the same answers (%)")
    ax.set_xticks(range(3), names)
    ax.set_xlabel("Grading method (V5 answers to the same 200 questions)")
    target_line(ax, -0.4)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    return img(fig, "V5 score under three graders")


def chart_topics(rows):
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    h = 0.38
    for idx, off, col, name in ((1, -h / 2, C4B, "4B"), (2, h / 2, C17, "1.7B")):
        ys = [r[idx]["pct"] for r in rows]
        ax.barh([i + off for i in range(len(rows))], ys, h, color=col, label=name)
        for i, v in enumerate(ys):
            ax.text(v + 1, i + off, f"{v:g}", va="center", fontsize=7.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylabel("Topic")
    ax.invert_yaxis()
    ax.set_xlim(0, 104)
    ax.set_xlabel("Fresh questions answered fully correctly (%)")
    ax.xaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.axvline(90, color=TARGET, lw=1.2, ls="--")
    ax.text(89, 9.6, "90% target", color=TARGET, fontsize=8, ha="right")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    return img(fig, "V6 fully correct by topic on the fresh questions")


# ---------------------------------------------------------------- tables
def table(head, rows, cls="", widths=None):
    cg = "".join(f'<col style="width:{w}%">' for w in widths) if widths else ""
    th = "".join(f"<th>{h}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><colgroup>{cg}</colgroup><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'


def frac(c):
    return f'{c["passed"]}/{c["total"]} ({c["strict_pass_pct"]:.1f}%)'


def set_cell(summary, key):
    c = summary[key]
    return f'{c["passed"]}/{c["total"]}'


def build_html() -> str:
    r4 = rescore["qwen3-4b"]["eval_200"]
    r17 = rescore["qwen3-1.7b"]["eval_200"]
    j4, j17 = judged["4b"], judged["1.7b"]
    f4, f17 = FRESH["qwen3-4b"], FRESH["qwen3-1.7b"]
    o4, o17 = OLD["qwen3-4b"], OLD["qwen3-1.7b"]

    css = f"""
@page {{ size: A4; margin: 16mm 16mm 17mm 16mm;
  @bottom-left {{ content: "SRI-LANKA-GPT accuracy report, V2 to V6"; font: 7.5pt 'Segoe UI', sans-serif; color: #6b7280; }}
  @bottom-right {{ content: "Page " counter(page) " of " counter(pages); font: 7.5pt 'Segoe UI', sans-serif; color: #6b7280; }} }}
@page :first {{ @bottom-left {{ content: ""; }} @bottom-right {{ content: ""; }} }}
* {{ box-sizing: border-box; }}
body {{ font: 9.8pt/1.45 'Segoe UI', 'DejaVu Sans', sans-serif; color: {INK}; margin: 0;
  -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
h1 {{ font-size: 27pt; line-height: 1.2; margin: 0 0 5mm; }}
h2 {{ font-size: 14pt; margin: 0 0 3mm; padding-bottom: 1mm; border-bottom: 1.5px solid {C4B}; break-after: avoid; }}
h3 {{ font-size: 10.8pt; margin: 4.5mm 0 1.5mm; break-after: avoid; }}
p {{ margin: 0 0 2.2mm; }} ul {{ margin: 0 0 2mm; padding-left: 5mm; }} li {{ margin-bottom: 1mm; }}
.title {{ padding-top: 70mm; }} .title .sub {{ font-size: 13pt; color: #55606c; margin-bottom: 14mm; }}
.title .by {{ font-size: 12pt; border-top: 3px solid {C4B}; padding-top: 4mm; width: 70mm; }}
.page {{ break-before: page; }}
.chart {{ display: block; width: 100%; margin: 1mm 0 2mm; break-inside: avoid; }}
table {{ width: 100%; border-collapse: collapse; font-size: 8.6pt; margin: 1.5mm 0 3mm; table-layout: fixed; }}
th, td {{ border-bottom: 1px solid #d8dbe0; padding: 1.3mm 1.5mm; text-align: left; vertical-align: top; overflow-wrap: break-word; }}
th {{ background: #eef1f4; font-weight: 600; }}
tr {{ break-inside: avoid; }}
.note {{ background: #f4f6f8; border-left: 3px solid {C4B}; padding: 2.5mm 3.5mm; margin: 2mm 0 3mm; break-inside: avoid; }}
.warn {{ border-left-color: {TARGET}; background: #fbf1f0; }}
.src {{ font-size: 7.8pt; color: #6b7280; }}
"""

    title = """
<div class="title">
<h1>SRI-LANKA-GPT<br>Accuracy report, V2 to V6</h1>
<div class="sub">How well small language models answer questions about Sri Lankan history and culture from memory</div>
<div class="by"><b>Shimrith Raj</b><br>2 January 2027</div>
</div>
"""

    def two(a, b):
        return f"{a:.1f}% / {b:.1f}%"

    headline = table(
        ["Version (model sizes)", "Keyword score, original 200<br>(1.7B / 4B)", "Fully correct, original 200<br>(1.7B / 4B)", "Fully correct, fresh 200<br>(1.7B / 4B)"],
        [["V2 (1.5B only)", f'{s_v2["combined_200"]["strict_pass_pct"]:.1f}%', "not measured", "not measured"],
         ["V3", two(comb(s_v3_17)["strict_pass_pct"], comb(s_v3_4)["strict_pass_pct"]), "not measured", "not measured"],
         ["V4", two(comb(s_v4_17)["strict_pass_pct"], comb(s_v4_4)["strict_pass_pct"]), "not measured", "not measured"],
         ["V5", two(comb(s_v5_17)["strict_pass_pct"], comb(s_v5_4)["strict_pass_pct"]), two(j17["judged_pct"], j4["judged_pct"]), "not measured"],
         ["<b>V6</b> (newer keyword grader)", two(o17["kw_pct"], o4["kw_pct"]), f'<b>{two(o17["pct"], o4["pct"])}</b>', f'<b>{two(f17["pct"], f4["pct"])}</b>']],
        widths=[25, 27, 25, 23])

    summary = f"""
<div class="page"></div>
<h2>Executive summary</h2>
<p><b>The project.</b> SRI-LANKA-GPT is a set of small open language models (Qwen3, in two sizes: 1.7 billion and 4 billion parameters,
written 1.7B and 4B) that were further trained, or "fine-tuned", to answer questions on Sri Lankan history and culture <b>from memory</b>.
The models get no internet search, documents or other tools while answering. The first version in this report, V2, used an older 1.5B model.</p>
<p><b>The goal.</b> At least 90% of answers <i>fully correct</i>, meaning the right fact with no wrong claim that matters, as judged by an AI grader.</p>
<div class="note warn"><b>The bottom line.</b> The goal has not been met. On 200 fresh questions that were never used to improve the models,
the latest version (V6) is fully correct on <b>{f4["pct"]:.1f}% (4B)</b> and <b>{f17["pct"]:.1f}% (1.7B)</b>.
On the original 200 questions it scores {o4["pct"]:.1f}% and {o17["pct"]:.1f}%, but those questions were studied over many versions, so they overstate what the models know.</div>
<h3>Results by version</h3>
{headline}
<p class="src">Keyword score (an automatic check for required words) is more generous than "fully correct" and the two must not be compared. Each figure comes from one training run and 200 questions. With the same newer keyword grader, V5 scores {pct(r17["new_passed"], 200):.1f}% / {pct(r4["new_passed"], 200):.1f}%.</p>
<h3>What the results show</h3>
<ul>
<li>On the original questions, the share of fully correct answers rose from V5 to V6: {j4["judged_pct"]:.1f}% to {o4["pct"]:.1f}% (4B) and {j17["judged_pct"]:.1f}% to {o17["pct"]:.1f}% (1.7B).</li>
<li>V5 was never tested on the fresh questions, so how much V6 improved on <i>new</i> questions is unknown.</li>
<li>The typical error is a confident swap: a similar but wrong name, place, date or law.</li>
<li>The proposed next step is to let the model look up relevant facts before it answers.</li>
</ul>
"""

    terms = f"""
<div class="page"></div>
<h2>How to read this report</h2>
<h3>How an answer is graded</h3>
{table(["Term", "Meaning"], [
    ["AI judge", "Another AI model (Claude Sonnet) that reads each answer next to the reference answer and the facts it must contain, then gives one of the three verdicts below."],
    ["Fully correct", "States the right fact and adds no wrong claim that matters to the question. Only these count towards the 90% goal."],
    ["Partial", "The main fact is right, but the answer is incomplete, hedged or also contains a clear error. It counts as a miss."],
    ["Wrong", "The main fact is wrong or missing, or a false assumption in the question is accepted."],
    ["Keyword score", "An automatic check that the answer contains certain required words. It is cheap and repeatable, but can pass an answer that also says false things."],
    ["False-premise question", "A question with a wrong assumption built in, for example asking why a building stands in a city where it does not. A good answer corrects the assumption."]], widths=[23, 77])}
<h3>The question sets</h3>
{table(["Set", "Questions", "Used for"], [
    ["Original 200", "200 (a first set of 50 and a second set of 150)", "Testing every version. Failures were studied and training changed in response, so later scores run high."],
    ["Development set", "80", "Choosing which training stage to keep. Not used as training data, but not a clean test either."],
    ["Fresh set", "200 (170 factual, 30 false-premise)", "The real test. Written from facts the models were taught, across 10 topics, and never used to change them. Scored only for V6."]], widths=[19, 27, 54])}
<h3>The training stages</h3>
{table(["Name", "In one line"], [
    ["Pretraining (CPT)", "The model reads many short passages stating the facts, to store them."],
    ["Question-and-answer tuning (SFT)", "The model practises answering questions in the wanted style."],
    ["Preference tuning (RPO)", "The model is shown a better and a worse answer and learns to prefer the better one."],
    ["Reward tuning (GRPO)", "The model writes answers, and those that follow set rules are rewarded."]], widths=[32, 68])}
<h3>How precise are the numbers?</h3>
<p>With 200 questions, chance alone moves a score by roughly ±5 to ±7 percentage points. With 80 it is about ±11, and with 20 about ±20.
Small differences should be read as ties. Each version was trained once, and one AI judge graded it, so another run or judge could give somewhat different figures.</p>
"""

    versions = table(["Version", "Models", "What changed"], [
        ["V2", "Qwen2.5, 1.5B", "First version measured here: pretraining, question-and-answer tuning and preference tuning."],
        ["V3", "Qwen3, 1.7B and 4B", "Moved to a newer model family; preference tuning on the model's own mistakes."],
        ["V4", "Qwen3; newer 4B base", "Higher-precision training."],
        ["V5", "Same as V4", "Fixed a training-strength bug; added reward tuning; stage chosen on the development set."],
        ["V6", "Same as V4", "The whole model pretrained on a new, larger set of facts; short answers; harder wrong examples in preference tuning."]], widths=[10, 22, 68])

    progress = f"""
<div class="page"></div>
<h2>Progress from V2 to V6</h2>
{versions}
<h3>Keyword score on the original 200 questions</h3>
{chart_versions()}
<p class="src">V6 (hatched) uses a corrected keyword grader. With that same grader V5 scores {pct(r17["new_passed"], 200):.1f}% (1.7B) and {pct(r4["new_passed"], 200):.1f}% (4B), which is the fairer comparison. On it the 4B scores lower in V6 than in V5, although the AI judge rates its answers much higher; the keyword score does not notice false extra claims. The 90% line is the goal for fully correct answers, not for this score.</p>
<h3>Fully correct answers, the measure the goal uses</h3>
{chart_judged()}
<p class="src">Changes of base model (V2 to V3, and the 4B in V4) mean that not all of the gain comes from better training.</p>
"""

    # ---------- V6
    results = []
    for n, m in MODELS:
        for label, t in (("original 200", OLD[m]), ("<b>fresh 200</b>", FRESH[m])):
            results.append([f"{n}, {label}", f"<b>{cf(t)}</b>", t["p"], t["w"], f'{t["kw"]}/{t["n"]} ({t["kw_pct"]:.1f}%)'])

    slices = []
    for lab, st, v54, v517 in (("First set (50)", ("v1",), "41/50 (82.0%)", "11/50 (22.0%)"),
                               ("Second set (150)", ("v2",), "83/150 (55.3%)", "35/150 (23.3%)"),
                               ("All 200", ("v1", "v2"), "124/200 (62.0%)", "46/200 (23.0%)")):
        slices.append([lab, v54, cf(tally(pick("qwen3-4b", sets=st))), v517, cf(tally(pick("qwen3-1.7b", sets=st)))])

    p_results = f"""
<div class="page"></div>
<h2>V6 results</h2>
{table(["Model and questions", "Fully correct (answers)", "Partial (answers)", "Wrong (answers)", "Keyword score (answers)"], results, widths=[24, 24, 13, 13, 26])}
<h3>Why the two sets of questions give different scores</h3>
<p>The original 200 questions were looked at after every version, and training was changed to fix what went wrong on them.
A model can then do well on them without knowing the subject as well as the score suggests. The fresh 200 were never used in this way.
Their lower scores, {f4["pct"]:.1f}% and {f17["pct"]:.1f}%, are the better guide to how the models will do on a new question.
The two sets also differ in content and difficulty, so not all of the gap can be put down to tuning.</p>
<h3>Original questions, V5 compared with V6 (fully correct)</h3>
{table(["Questions", "4B, V5", "4B, V6", "1.7B, V5", "1.7B, V6"], slices, widths=[24, 19, 19, 19, 19])}
<p>Both models improved clearly over V5 on these questions. Some of the gain is likely to be real, from better data and training, and some may be
familiarity with the questions. This run cannot separate the two.</p>
"""

    k = {x["kind"]: x for x in dc["per_kind"]}
    dev_rows = []
    for stage, lab in (("sft_epoch1", "Question-and-answer, pass 1"), ("sft_epoch2", "Question-and-answer, pass 2"),
                       ("sft_soup", "Average of the two passes"), ("sft", "Question-and-answer, final"),
                       ("rpo", "Preference tuning"), ("grpo", "Reward tuning")):
        row = [lab]
        for _, m in MODELS:
            t = tally(pick(m, stage, ("dev80",)))
            won = WIN[m] == stage
            row += [f"<b>{cf(t)}, kept</b>" if won else cf(t), f'{t["kw_pct"]:.1f}%']
        dev_rows.append(row)

    p_train = f"""
<div class="page"></div>
<h2>How V6 was trained</h2>
<p>Each model went through the four stages in order: pretraining, question-and-answer tuning, preference tuning and reward tuning.
The stage with the best keyword score on the 80 development questions was kept, and only that one was tested on the fresh questions.</p>
<ul>
<li><b>Facts:</b> a list of 1,960 facts, turned into 23,400 training passages and 3,513 short question-and-answer pairs (covering 1,935 facts), plus 253 checked false-premise examples.</li>
<li><b>Data quality:</b> the training text was written by an AI model. A second AI model checked a sample of 60 items from the first attempt and passed only {dc["pass"]}.
Common faults were made-up filler and true questions labelled as false. After corrections, a new sample passed 83.3%, with false-premise examples still the weakest.</li>
<li><b>Computing:</b> one NVIDIA A100 graphics processor (40 GB) rented through Google Colab. Training took 78.8 minutes for the 1.7B and 143.5 minutes for the 4B, about 36.6 Colab compute units in total.</li>
</ul>
<h3>Development set (80 questions) after each stage</h3>
{table(["Training stage", "4B fully correct", "4B keyword", "1.7B fully correct", "1.7B keyword"], dev_rows, widths=[28, 22, 13, 24, 13])}
<p>For the 4B, the later stages did not improve on question-and-answer tuning. For the 1.7B, preference tuning was kept; it tied with reward tuning
on fully correct answers and was ahead on keywords. Differences of a few questions out of 80 are within chance.</p>
"""

    cats = [(lab, tally(pick("qwen3-4b", "final", category=key)), tally(pick("qwen3-1.7b", "final", category=key)))
            for lab, key in (("Factual", "core_factual"), ("False premise", "false_premise"))]
    cat_rows = [[f'{lab} ({a["n"]} questions)', cf(a), a["p"], a["w"], cf(b), b["p"], b["w"]] for lab, a, b in cats]
    pillar_keys = [
        ("World Heritage sites and landmarks", "unesco_landmarks"), ("Cuisine and food", "cuisine_food"),
        ("Geography and climate", "geography_climate"), ("People, languages, society", "people_languages_society"),
        ("Colonial and modern history", "colonial_modern_history"), ("Economy, government, symbols", "economy_governance_symbols"),
        ("Wildlife and biodiversity", "wildlife_biodiversity"), ("Culture, arts, festivals", "culture_arts_festivals"),
        ("Religions and philosophy", "religions_philosophy"), ("Ancient and medieval history", "ancient_medieval_history"),
    ]
    pil = [(n, tally(pick("qwen3-4b", "final", pillar=key)), tally(pick("qwen3-1.7b", "final", pillar=key))) for n, key in pillar_keys]
    pil.sort(key=lambda x: -x[1]["c"])

    p_fresh = f"""
<div class="page"></div>
<h2>Results on the fresh questions</h2>
<h3>By type of question</h3>
{table(["Type", "4B fully correct", "4B partial", "4B wrong", "1.7B fully correct", "1.7B partial", "1.7B wrong"], cat_rows, widths=[22, 18, 9, 9, 24, 9, 9])}
<p>Both models do much worse when a question contains a false assumption than when it is a plain factual question.</p>
<h3>By topic: share of answers fully correct (20 questions per topic)</h3>
{chart_topics(pil)}
<p class="src">With only 20 questions per topic, each score could be off by about ±20 points, so only large gaps are meaningful.</p>
"""

    answers = {(e["model_key"], e["id"]): e for _, m in MODELS for e in pick(m, "final")}
    ex_rows = []
    for name, num in (("4B", "139"), ("4B", "024"), ("4B", "156"), ("4B", "029"), ("1.7B", "039"), ("4B", "021")):
        e = answers[("qwen3-" + name.lower(), "eval_v3__core_factual__" + num)]
        assert verdict(e) == "WRONG"
        g = gold[e["id"]]
        ex_rows.append([html.escape(g["question"]), f'<b>{name}:</b> {html.escape(e["answer"])}', html.escape(g["reference_answer"])])
    denied = {}
    for _, m in MODELS:
        d = [e for e in pick(m, "final", category="core_factual") if e["answer"].lower().startswith("the premise is wrong")]
        denied[m] = (len(d), sum(verdict(e) != "CORRECT" for e in d))

    p_miss = f"""
<div class="page"></div>
<h2>Examples of wrong answers</h2>
<p>These are real answers to fresh questions, copied without editing. The reference answers are the project's own.</p>
{table(["Question", "Model's answer", "Reference answer"], ex_rows, widths=[27, 38, 35])}
<p>Most show the confident swap: a related name, place or law given in place of the right one. The last shows a second problem, where the model
says a true question rests on a false assumption. Of the {cats[0][1]["n"]} factual questions, all of them sound, the 4B began "The premise is wrong" on
{denied["qwen3-4b"][0]} ({denied["qwen3-4b"][1]} of those were not fully correct) and the 1.7B on {denied["qwen3-1.7b"][0]} ({denied["qwen3-1.7b"][1]} not fully correct).
A likely cause is the training on false-premise examples, though this has not been tested.</p>
"""

    p_limits = f"""
<div class="page"></div>
<h2>Limits of these results, and what comes next</h2>
<h3>Limits</h3>
<ul>
<li><b>One judge.</b> All verdicts come from one AI model. In V5, a second model re-checked 29 verdicts and agreed on all of them as to pass or fail. For V6, only six "wrong" verdicts on the 1.7B were checked by hand; all six held.</li>
<li><b>One run.</b> Each version was trained once. Chance in the choice of questions alone is about ±5 to ±7 points on 200 questions.</li>
<li><b>Original questions run high.</b> Training was shaped by earlier failures on them. Before V6, 23 training items that nearly copied test or development questions were removed; V5 and earlier were trained without that clean-up. In V4, the stage to keep was chosen using the original questions themselves.</li>
<li><b>Fresh questions test taught facts only.</b> They do not show how the models do on Sri Lankan topics they were never taught.</li>
<li><b>Unknown.</b> V5 was never scored on the fresh questions, so the V5 to V6 change on new questions cannot be stated.</li>
</ul>
<h3>What V5 had already shown</h3>
<p>The same V5 answers score very differently depending on how they are graded. This is why the goal is set on the AI judge's "fully correct".
For the 4B, most V5 misses had the main fact right but were incomplete or added a false detail; the 1.7B more often did not know the fact.</p>
{chart_graders()}
<h3>What next</h3>
<p>Memory alone looks unlikely to reach 90% on new questions: the 4B is {90 - f4["pct"]:.1f} points short and the 1.7B {90 - f17["pct"]:.1f}.
An earlier expectation that the 4B could get there from memory has not held. Two steps are proposed:</p>
<ol>
<li>Sort the wrong answers on the fresh set by cause: fact never learned, look-alike swap, sound question rejected, or extra false detail.</li>
<li>Add a look-up step, so that the model is given the relevant facts to read before it answers. This changes the test from memory alone, and results should be reported that way.</li>
</ol>
<p>Once the fresh questions have been used to guide changes they are no longer fresh, so a new unseen set will be needed for the next version.</p>
"""

    per_version = []
    for lab, e in (("V3 1.7B", s_v3_17), ("V3 4B", s_v3_4), ("V4 1.7B", s_v4_17), ("V4 4B", s_v4_4), ("V5 1.7B", s_v5_17), ("V5 4B", s_v5_4)):
        b = e["eval_200"]["by_eval_set"]
        per_version.append([lab, frac(comb(e)), set_cell(b, "eval_v1"), set_cell(b, "eval_v2")])
    b2 = s_v2["by_eval_set"]
    per_version.insert(0, ["V2 1.5B", frac(s_v2["combined_200"]), set_cell(b2, "eval_v1"), set_cell(b2, "eval_v2")])

    p_app = f"""
<div class="page"></div>
<h2>Appendix: method notes and sources</h2>
<h3>Keyword score detail, original questions (answers passed)</h3>
{table(["Model", "All 200", "First set (50)", "Second set (150)"], per_version, widths=[22, 34, 22, 22])}
<p class="src">V2 to V5 use the original grader. V2 was also run a second time on different hardware and scored 96/200 (48.0%); the table shows the run that shares its set-up with the earlier baselines.</p>
<h3>Method</h3>
<ul>
<li>V6 was trained on 1 and 2 January 2027. Question-and-answer tuning used a small add-on layer (LoRA, rank 64); pretraining updated the whole model.</li>
<li>V6 verdicts were given by Claude Sonnet during training. V5 was judged by Claude Sonnet after training.</li>
<li>All percentages are answers passed divided by questions asked.</li>
</ul>
<h3>Data sources, as paths in the project folder</h3>
{table(["Figures", "File or folder"], [
    ["V2 to V5 keyword scores", "data/eval/reports/ (evaluation summaries and rescoring)"],
    ["V5 verdicts", "data/eval/reports/judged_qwen3-*_v5.json; ACCURACY_REPORT_V5_JUDGED.md"],
    ["V6 answers, stages, timings", "dashboard/runs/v6_20270101_203602/events.jsonl"],
    ["V6 verdicts", "dashboard/runs/v6_20270101_203602/verdicts.jsonl"],
    ["Fresh questions", "data/eval/sri_lanka_eval_v3.jsonl"],
    ["Data quality, facts, compute units", "PROJECT_CONTEXT.md; dashboard/runs/datacheck_20270101_230004/"]], widths=[30, 70])}
"""

    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        "<title>SRI-LANKA-GPT Accuracy Report, V2 to V6</title>"
        '<meta name="author" content="Shimrith Raj">'
        f"<style>{css}</style></head><body>{title}{summary}{terms}{progress}{p_results}{p_train}{p_fresh}{p_miss}{p_limits}{p_app}</body></html>"
    )


def render_pdf() -> str:
    try:
        from weasyprint import HTML

        HTML(filename=str(HTML_PATH), base_url=str(OUT)).write_pdf(str(PDF_PATH))
        return "weasyprint"
    except (ImportError, OSError) as exc:
        reason = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
        print(f"WeasyPrint unavailable ({reason}); using a headless browser.")

    candidates = [
        shutil.which("msedge"),
        shutil.which("chrome"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    browser = next((c for c in candidates if c and Path(c).exists()), None)
    if not browser:
        raise SystemExit("No PDF engine: install Pango for WeasyPrint, or Edge/Chrome.")
    PDF_PATH.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        subprocess.run(
            [browser, "--headless=new", "--disable-gpu", f"--user-data-dir={profile}",
             "--no-pdf-header-footer", f"--print-to-pdf={PDF_PATH}", HTML_PATH.as_uri()],
            check=True, timeout=180, capture_output=True,
        )
    if not PDF_PATH.exists():
        raise SystemExit("The browser did not write the PDF.")
    return Path(browser).stem


def main() -> None:
    OUT.mkdir(exist_ok=True)
    HTML_PATH.write_text(build_html(), encoding="utf-8")
    engine = render_pdf()
    print(f"{PDF_PATH} written with {engine}")


if __name__ == "__main__":
    main()
