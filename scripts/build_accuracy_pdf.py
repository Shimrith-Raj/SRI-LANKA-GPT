#!/usr/bin/env python3
"""Build the SRI-LANKA-GPT V2 -> V6 accuracy report.

Writes reports/accuracy_v2_v6.html and reports/ACCURACY_REPORT_V2_TO_V6.pdf.
Scores are read from data/eval/reports/*.json where a JSON file holds them; the
few figures that exist only in Markdown are typed in below and tagged with their
source ([S..], listed in the report's appendix).

PDF engine: WeasyPrint if its native libraries (Pango/GObject) load, otherwise
headless Microsoft Edge or Google Chrome.

    python scripts/build_accuracy_pdf.py
"""
from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
import tempfile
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
    ax.text(ax.get_xlim()[0] + 0.05, 91.5, "90% target (V6 metric)", color=TARGET, fontsize=8, ha="left")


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
    value_axis(ax, "Keyword strict pass (%)")
    ax.set_xticks(range(4), ["V2", "V3", "V4", "V5"])
    ax.set_xlabel("Model version (200 questions: eval v1 + v2, original keyword grader)")
    target_line(ax, -0.4)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    return img(fig, "Keyword strict pass by version and model size")


def chart_graders():
    fig, ax = plt.subplots(figsize=(7.0, 2.45))
    w = 0.36
    names = ["Original keyword\ngrader", "V6-fixed keyword\ngrader (rescore)", "AI judge:\nfully correct"]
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


PILLARS = [  # ACCURACY_REPORT_V5_JUDGED.md section 3 [S1]
    ("UNESCO landmarks", 16, 19, 7, 12),
    ("Cuisine and food", 15, 16, 5, 9),
    ("Geography and climate", 14, 19, 5, 14),
    ("People, languages, society", 14, 19, 3, 9),
    ("Colonial and modern history", 13, 19, 5, 9),
    ("Economy, governance, symbols", 13, 19, 4, 11),
    ("Wildlife and biodiversity", 12, 17, 4, 10),
    ("Culture, arts, festivals", 11, 19, 3, 9),
    ("Religions and philosophy", 9, 16, 5, 13),
    ("Ancient and medieval history", 7, 16, 5, 10),
]


def chart_pillars():
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    h = 0.38
    for idx, off, col, name in ((1, -h / 2, C4B, "V5 4B"), (3, h / 2, C17, "V5 1.7B")):
        ys = [p[idx] * 5 for p in PILLARS]
        ax.barh([i + off for i in range(len(PILLARS))], ys, h, color=col, label=name)
        for i, v in enumerate(ys):
            ax.text(v + 1, i + off, f"{v}", va="center", fontsize=7.5)
    ax.set_yticks(range(len(PILLARS)), [p[0] for p in PILLARS])
    ax.invert_yaxis()
    ax.set_xlim(0, 104)
    ax.set_xlabel("Fully correct, AI judged (%), 20 questions per pillar")
    ax.xaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.axvline(90, color=TARGET, lw=1.2, ls="--")
    ax.text(89, 9.6, "90% target", color=TARGET, fontsize=8, ha="right")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    return img(fig, "V5 fully correct by pillar")


def chart_length():
    fig, ax = plt.subplots(figsize=(7.0, 2.1))
    w = 0.36
    for off, col, name, ys in (
        (-w / 2, C4B, "V5 4B", [68, 40]),
        (w / 2, C17, "V5 1.7B", [26, 16]),
    ):
        b = ax.bar([i + off for i in range(2)], ys, w, color=col, label=name)
        label_bars(ax, b, ys)
    value_axis(ax, "Fully correct (%)")
    ax.set_xticks(range(2), ["30 words or fewer", "More than 30 words"])
    ax.set_xlabel("Answer length")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    return img(fig, "V5 fully correct by answer length")


def chart_datacheck():
    kinds = {k["kind"]: k for k in dc["per_kind"]}
    order = [
        ("pairs", "Entity pairs", 89),
        ("short_sft", "Short Q&A", 92),
        ("false_premise", "False premise", 89),
        ("rewrite", "Rewrites", 73),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    w = 0.36
    teach = [t for _, _, t in order]
    indep = [round(kinds[k]["pass_pct"]) for k, _, _ in order]
    b = ax.bar([i - w / 2 for i in range(4)], teach, w, color=C15, label="Teacher's own check (all items)")
    label_bars(ax, b, teach)
    b = ax.bar([i + w / 2 for i in range(4)], indep, w, color=C4B, label="Gemini Helium (15 sampled per type)")
    label_bars(ax, b, indep)
    value_axis(ax, "Pass rate (%)")
    ax.set_xticks(range(4), [n for _, n, _ in order])
    ax.set_xlabel("Type of generated training data (first datagen run)")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    return img(fig, "Teacher self-check versus independent check")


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


def score_row(label, summary_200, by_set, cats, concept):
    return [
        label,
        f"<b>{frac(summary_200)}</b>",
        set_cell(by_set, "eval_v1"),
        set_cell(by_set, "eval_v2"),
        f"{concept:.1f}%",
        set_cell(cats, "false_premise"),
        set_cell(cats, "robustness_retention"),
    ]


def row_from(label, entry):
    e = entry["eval_200"]
    c = comb(entry)
    return score_row(label, c, e["by_eval_set"], e["by_category"], c["concept_hit_pct"])


def row_three(label, key):
    s = three[key]["summary"]
    c = s["combined_200"]
    return score_row(label, c, s["by_eval_set"], s["by_category"], c["concept_hit_pct"])


SCORE_HEAD = ["Model", "Strict pass, 200", "v1 (50)", "v2 (150)", "Concept hit", "False premise (30)", "General knowledge (20)"]
SCORE_W = [22, 20, 10, 10, 12, 13, 13]


def build_html() -> str:
    r4 = rescore["qwen3-4b"]["eval_200"]
    r17 = rescore["qwen3-1.7b"]["eval_200"]
    j4, j17 = judged["4b"], judged["1.7b"]

    css = f"""
@page {{ size: A4; margin: 15mm 15mm 16mm 15mm;
  @bottom-left {{ content: "SRI-LANKA-GPT accuracy report, V2 to V6"; font: 7.5pt 'Segoe UI', sans-serif; color: #6b7280; }}
  @bottom-right {{ content: counter(page) " / " counter(pages); font: 7.5pt 'Segoe UI', sans-serif; color: #6b7280; }} }}
* {{ box-sizing: border-box; }}
body {{ font: 9.4pt/1.42 'Segoe UI', 'DejaVu Sans', sans-serif; color: {INK}; margin: 0;
  -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
h1 {{ font-size: 18pt; margin: 0 0 1mm; }}
h2 {{ font-size: 13pt; margin: 0 0 2.5mm; padding-bottom: 1mm; border-bottom: 1.5px solid {C4B}; break-after: avoid; }}
h3 {{ font-size: 10.5pt; margin: 4mm 0 1.5mm; break-after: avoid; }}
p {{ margin: 0 0 2mm; }} ul {{ margin: 0 0 2mm; padding-left: 5mm; }} li {{ margin-bottom: 0.8mm; }}
.meta {{ color: #55606c; margin-bottom: 3mm; }}
.page {{ break-before: page; }}
.chart {{ display: block; width: 100%; margin: 1mm 0 2mm; break-inside: avoid; }}
table {{ width: 100%; border-collapse: collapse; font-size: 8.3pt; margin: 1.5mm 0 2.5mm; table-layout: fixed; }}
th, td {{ border-bottom: 1px solid #d8dbe0; padding: 1.2mm 1.4mm; text-align: left; vertical-align: top; overflow-wrap: break-word; }}
th {{ background: #eef1f4; font-weight: 600; }}
tr {{ break-inside: avoid; }}
.note {{ background: #f4f6f8; border-left: 3px solid {C4B}; padding: 2mm 3mm; margin: 2mm 0; break-inside: avoid; }}
.warn {{ border-left-color: {TARGET}; background: #fbf1f0; }}
.src {{ font-size: 7.4pt; color: #6b7280; }}
.fill td {{ height: 6.5mm; }}
.tight h3 {{ margin-top: 2.5mm; }} .tight table {{ margin: 1mm 0 1.5mm; }} .tight td, .tight th {{ padding: 0.75mm 1.4mm; }}
.ph {{ border: 1.5px dashed {TARGET}; padding: 2mm 3mm; break-inside: avoid; }}
"""

    # ---------- page 1
    p1 = f"""
<h1>SRI-LANKA-GPT: accuracy report, V2 to V6</h1>
<div class="meta">Creator: <b>Shimrith Raj</b> &nbsp;|&nbsp; 1 January 2027 &nbsp;|&nbsp; Closed book: weights only, no retrieval or tools</div>
<div class="note"><b>In plain words.</b> By the old keyword test, the larger (4B) model climbed from {comb(s_v3_4)["strict_pass_pct"]:g}% (V3)
to {comb(s_v5_4)["strict_pass_pct"]:g}% (V5). That test is generous and partly contaminated. When an AI judge asked whether each V5 answer
was <i>fully correct</i>, the scores were <b>{j4["judged_pct"]:g}% (4B)</b> and <b>{j17["judged_pct"]:g}% (1.7B)</b>.
The target is 90% fully correct, so V5 does not meet it. V6 has not been trained yet.</div>
<h3>Keyword score by version and model size <span class="src">[S2][S3][S4][S5]</span></h3>
{chart_versions()}
<h3>The same V5 answers, graded three ways <span class="src">[S1][S5][S6][S7]</span></h3>
{chart_graders()}
<p class="src">Only the third pair of bars is the metric the 90% target is defined on. Keyword bars must not be compared with it.</p>
"""

    # ---------- comparability + per version
    overview = table(
        ["Version", "Base model(s)", "Training recipe (one line)", "Eval set", "Grader", "Headline score"],
        [
            ["V2", "Qwen2.5-1.5B-Instruct", "Text pretraining with 10% chat replay, question-answer tuning (SFT), preference tuning (DPO); LoRA r=64 [S8]",
             "v1 (50) + v2 (150)", "Keyword", f'{frac(s_v2["combined_200"])} [S2]'],
            ["V3", "Qwen3-1.7B; Qwen3-4B", "Rewritten-fact pretraining, SFT with embedding noise, preference tuning on the model's own mistakes; 4-bit, r=64 [S9]",
             "v1 + v2", "Keyword", f"1.7B {comb(s_v3_17)['strict_pass_pct']:.1f}%<br>4B {comb(s_v3_4)['strict_pass_pct']:.1f}% [S3]"],
            ["V4", "Qwen3-1.7B; Qwen3-4B-Instruct-2507", "16-bit; pretraining, SFT with checkpoint averaging, gentle preference tuning (RPO); r=128 / 96 [S4][S10]",
             "v1 + v2", "Keyword", f"1.7B {comb(s_v4_17)['strict_pass_pct']:.1f}%<br>4B {comb(s_v4_4)['strict_pass_pct']:.1f}% [S4]"],
            ["V5", "Same as V4", "Fixed LoRA scaling (r=64 / 96), isolated documents, SFT, RPO, reward tuning (GRPO); stage picked on a separate 80-question dev set [S5][S11]",
             "v1 + v2", "Keyword <b>and</b> AI judge", f"Keyword: 1.7B {comb(s_v5_17)['strict_pass_pct']:.1f}%, 4B {comb(s_v5_4)['strict_pass_pct']:.1f}% [S5]<br><b>Fully correct: 1.7B {j17['judged_pct']:.1f}%, 4B {j4['judged_pct']:.1f}%</b> [S7]"],
            ["V6", "Same as V4/V5 bases", "Full fine-tuning pretraining, short-answer SFT, RPO with extra negatives, optional GRPO [S12]",
             "v1 + v2 and fresh v3 (200)", "AI judge", "<b>Not trained. No score.</b> [S12]"],
        ],
        widths=[9, 15, 30, 11, 11, 24],
    )
    p2 = f"""
<div class="page"></div>
<h2>Versions at a glance</h2>
{overview}
<h3>Read this before comparing versions</h3>
<ul>
<li><b>Base models changed.</b> V2 used Qwen2.5-1.5B-Instruct. V3 moved to Qwen3-1.7B and Qwen3-4B. V4 swapped the 4B base to Qwen3-4B-Instruct-2507. Gains across those steps mix a better base with better training. <span class="src">[S2][S3][S4]</span></li>
<li><b>Metric names.</b> "Strict pass" means the keyword grader found every required term. "Concept hit" is the share of required terms found. "Fully correct" is an AI judge's CORRECT verdict: gold fact stated and no other wrong claim that matters. Only V5 has judged scores. <span class="src">[S1]</span></li>
<li><b>Graders changed.</b> The V5 report describes the old score as the V5 grader plus hand overrides. V6 removed per-item overrides for 6 IDs, added 5 aliases, fixed 5 rubrics and added normalisation. Only V5 was rescored with it; V2 to V4 were not. Each Colab trainer carries its own copy of the keyword grader, and this report did not re-check that the copies behave identically. <span class="src">[S1][S6][S12]</span></li>
<li><b>Eval sets.</b> V2 to V5 use the same 200 questions (v1: 50, v2: 150), but the rubrics were edited at V6. The fresh eval v3 (200 questions) has never been scored by any version. <span class="src">[S1][S12]</span></li>
<li><b>Contamination.</b> V5 training data was written after studying V4's failed eval questions, so the 200-question score overstates V5. On the 80-question dev set (never trained on) the V5 winners scored 53/80 (66%, 4B) and 35/80 (44%, 1.7B). That set was used to pick the winning stage, so it is not fully untouched either. <span class="src">[S5][S13]</span></li>
<li><b>Leaks.</b> V6 removed 23 training rows that near-duplicated eval or dev questions. V5 was trained before that cleanup, although earlier reports stated zero leakage. <span class="src">[S1][S11][S18]</span></li>
<li><b>Selection on the test set.</b> V4 kept whichever of SFT or RPO scored higher on the 200 eval questions themselves, which flatters V4 slightly. <span class="src">[S10]</span></li>
<li><b>Two V2 runs exist.</b> The Colab run scored v1 {colab_v2["eval_v1"]["passed"]}/50 and v2 {colab_v2["eval_v2"]["passed"]}/150 (together {colab_v2["eval_v1"]["passed"] + colab_v2["eval_v2"]["passed"]}/200, 48.0%). The later local 4-bit run scored 99/200. This report charts the local run, because the base and V1 baselines come from the same run. <span class="src">[S2][S14]</span></li>
<li><b>Sampling error.</b> On 200 questions the 95% margin is about ±7 points at 62% and ±6 points at 23%. Differences of a few points are noise. <span class="src">[S1]</span></li>
</ul>
"""

    # ---------- per version detail
    p3 = f"""
<div class="page tight">
<h2>Per-version results (keyword grader, original rubrics)</h2>
<h3>V2 and baselines: Qwen2.5-1.5B <span class="src">[S2]</span></h3>
<p>Evaluated locally on an RTX 3050 with greedy decoding. V1 and the untrained base are shown for reference only.</p>
{table(SCORE_HEAD, [row_three("Base (untrained)", "qwen_base"), row_three("V1", "v1_round4"), row_three("<b>V2</b>", "v2_instruct_r64_dpo")], widths=SCORE_W)}
<p class="src">Colab run of V2 [S14]: v1 66.0% strict, v2 42.0% strict (63.3% concept hit). The V2 folder's own README describes 4,862 pretraining passages, 1,788 SFT rows and 579 preference pairs [S8].</p>
<h3>V3: move to Qwen3 <span class="src">[S3]</span></h3>
{table(SCORE_HEAD, [row_from("V3 1.7B", s_v3_17), row_from("V3 4B", s_v3_4)], widths=SCORE_W)}
<p>The 4B gained on V2 mainly on the v2 set and on false premises (15/30). The 1.7B did not beat V2 overall. A pre-training research note had projected 74 to 84% on v2 for the 4B; the measured strict score was 56.0%. <span class="src">[S3][S9]</span></p>
<h3>V4: 16-bit training, new 4B base <span class="src">[S4]</span></h3>
{table(SCORE_HEAD, [row_from("V4 1.7B", s_v4_17), row_from("V4 4B-2507", s_v4_4)], widths=SCORE_W)}
<p>Preference tuning moved the 4B from 125 to 127 and the 1.7B from 102 to 109. The 1.7B lost general knowledge (17/20 in V3 to 14/20). A later diagnosis found that training effectively stopped at step 100 because of a LoRA scaling error. <span class="src">[S4][S11]</span></p>
<h3>V5: fixed scaling, dev-set selection <span class="src">[S5]</span></h3>
{table(SCORE_HEAD, [row_from("V5 1.7B (GRPO)", s_v5_17), row_from("V5 4B (RPO)", s_v5_4)], widths=SCORE_W)}
{table(["Score after each stage", "SFT", "RPO", "GRPO"],
       [["4B, 200 eval / 80 dev", "162 / 50", "<b>164 / 53</b> (chosen)", "166 / 54 (rejected: Chinese-character answer on dev)"],
        ["1.7B, 200 eval / 80 dev", "112 / 34", "108 / 35", "<b>112 / 35</b> (chosen)"]], widths=[28, 14, 22, 36])}
<p class="src">Stage counts [S5]; reason for the rejection [S13]. A "calibrated" overlay that drops some unasked bonus keywords gave 83.5% (4B) and 56.5% (1.7B); it is not used elsewhere in this report [S5][S13].</p>
<h3>V5 with the V6-fixed keyword grader <span class="src">[S6]</span></h3>
{table(["Model", "Original", "Rescored", "Core factual (100)", "False premise (30)", "General knowledge (20)", "v1 (50)"],
       [[f"V5 {n}", f'{r["old_passed"]}/200', f'<b>{r["new_passed"]}/200 ({pct(r["new_passed"], 200):.1f}%)</b>']
        + [f'{r["by_category"][k]["old"]} to {r["by_category"][k]["new"]}' for k in ("core_factual", "false_premise", "robustness_retention", "v1_core")]
        for n, r in (("4B", r4), ("1.7B", r17))], widths=[12, 13, 19, 15, 14, 15, 12])}
<p class="src">The rescore still credits answers that contain false extra claims [S1].</p>
</div>
"""

    # ---------- V5 deep dive
    p5 = f"""
<div class="page"></div>
<h2>V5 deep dive: AI-judged results</h2>
<p>A Claude Sonnet judge graded all 200 answers of each model. Claude Opus hand-checked 29 verdicts and agreed 29/29 on pass versus fail. <span class="src">[S1][S15]</span></p>
{table(["Model", "Fully correct (CORRECT)", "Core fact right (CORRECT or PARTIAL)", "Wrong", "Questions short of 90%"],
       [["V5 4B", f'<b>{j4["judged_passed"]}/200 ({j4["judged_pct"]:.1f}%)</b>', f'179/200 ({j4["lenient_pct"]:.1f}%)', "21", "56"],
        ["V5 1.7B", f'<b>{j17["judged_passed"]}/200 ({j17["judged_pct"]:.1f}%)</b>', f'106/200 ({j17["lenient_pct"]:.1f}%)', "94", "134"]],
       widths=[14, 24, 30, 12, 20])}
<h3>By test set and category <span class="src">[S1][S7]</span></h3>
{table(["Slice", "4B fully correct", "4B core fact", "1.7B fully correct", "1.7B core fact"],
       [["Eval v1 (50)", "41/50 (82.0%)", "48 (96.0%)", "11/50 (22.0%)", "31 (62.0%)"],
        ["Eval v2 (150)", "83/150 (55.3%)", "131 (87.3%)", "35/150 (23.3%)", "75 (50.0%)"],
        ["v2 core factual (100)", "52/100 (52.0%)", "87 (87.0%)", "19/100 (19.0%)", "46 (46.0%)"],
        ["v2 false premise (30)", "16/30 (53.3%)", "25 (83.3%)", "5/30 (16.7%)", "12 (40.0%)"],
        ["v2 general knowledge (20)", "15/20 (75.0%)", "19 (95.0%)", "11/20 (55.0%)", "17 (85.0%)"]],
       widths=[28, 19, 17, 19, 17])}
<h3>By answer length <span class="src">[S1]</span></h3>
{chart_length()}
<p>4B: 107/158 short answers fully correct against 17/42 long ones. 1.7B: 36/136 against 10/64. The median CORRECT 4B answer is 23 words, the median PARTIAL one 29. <span class="src">[S1]</span></p>
<h3>By topic pillar <span class="src">[S1]</span></h3>
{chart_pillars()}
{table(["Pillar (of 20)", "4B fully", "4B core fact", "1.7B fully", "1.7B core fact"],
       [[p[0], p[1], p[2], p[3], p[4]] for p in PILLARS], widths=[40, 15, 15, 15, 15])}
<h3>Why answers fail <span class="src">[S1]</span></h3>
<ul>
<li><b>4B: knows the answer but pads it.</b> The core fact is right in 179 answers, yet 55 of those add an unasked false detail (wrong reign year, invented battle, wrong Act number). Only 21 are wrong at the core, including look-alike swaps (Nallur for Kataragama) and 5 accepted false premises.</li>
<li><b>1.7B: weak recall and padding.</b> 94 answers are wrong at the core and 60 more are padded with false details. A spot check found the needed fact in the training data for 20/20 failures. It accepts 18 of 30 false premises.</li>
<li><b>Limits.</b> The 200 questions have been tuned against over many versions, so treat the results as optimistic. V5 has not been scored on eval v3, and its dev-80 answers were not saved.</li>
</ul>
"""

    # ---------- V6
    k = {x["kind"]: x for x in dc["per_kind"]}

    def passed(name):
        return f'{k[name]["pass"]}/{k[name]["judged"]}'

    blank = ["", "", "", "", ""]
    p_v6 = f"""
<div class="page"></div>
<h2>V6 status</h2>
<div class="note warn"><b>V6 has NOT been trained. No V6 accuracy exists.</b> Nothing on this page or the next is a model score.
The trainer has not yet run on a GPU. <span class="src">[S12]</span></div>
<h3>Done so far <span class="src">[S12]</span></h3>
<ul>
<li>Fair measurement: shared keyword grader, AI judge, leak cleanup and an honest V5 baseline.</li>
<li>Fact bank: <b>1,960 facts</b>.</li>
<li>Eval v3: <b>200 fresh questions</b> (17 core plus 3 false-premise per pillar), never to be trained on and scored once per version.</li>
<li>First data-generation run (teacher: Qwen3-30B; about 39 minutes on an A100): 19,890 pretraining rows, 3,511 short-answer rows and 378 false-premise rows, covering 1,933 of the 1,960 facts.</li>
<li>Training code, live dashboard and judged benchmark script built.</li>
</ul>
<h3>Independent check of the generated data <span class="src">[S12][S16]</span></h3>
<p>Gemini Helium checked a sample of 60 items: {dc["pass"]}/{dc["judged"]} passed ({dc["pass_pct"]:g}%, 95% interval {dc["lo_pct"]:g} to {dc["hi_pct"]:g}%).
Entity pairs <b>{passed("pairs")}</b>, short Q&amp;A <b>{passed("short_sft")}</b>, false premise <b>{passed("false_premise")}</b>, rewrites <b>{passed("rewrite")}</b>.
The teacher had passed 15 of the items Helium failed.</p>
{chart_datacheck()}
<p>Two failure patterns:</p>
<ul>
<li><b>Filler padding.</b> Rewrites padded thin facts with plausible text that was not in the facts. This is the same extra-claims habit that cost V5 the most.</li>
<li><b>True questions called false premises.</b> Some questions were true, but the answer said the premise was wrong (for example, on the 20th Amendment).</li>
</ul>
<h3>V6.1 data fix</h3>
<p>Rewrite length now scales with the number of facts, filler phrases are banned, temperature is 0.5, false-premise questions must contain the wrong name, and verification goes sentence by sentence <span class="src">[S12]</span>.
As of 1 January 2027 the fix is running on Colab <span class="src">[S17]</span>. Its results are not in the repository yet.</p>

<div class="page"></div>
<h2>V6 plan, target and placeholder</h2>
<h3>Planned trainer <span class="src">[S12]</span></h3>
{table(["Stage", "What it does"],
       [["1. Pretraining (CPT)", "Full fine-tuning on the rewritten facts, 2 epochs"],
        ["2. Question-answer (SFT)", "Short answers (40 words or fewer in the new data) plus false-premise corrections; checkpoint picked on dev-80"],
        ["3. Preference (RPO)", "The model's own mistakes, plus 300 confuser-swap and 300 padding negatives"],
        ["4. Reward (GRPO, optional)", "Penalises answers over 40 words"]], widths=[28, 72])}
<h3>Target and realistic expectation</h3>
<p><b>Target:</b> 90% fully correct for both models, on the old 200 questions and on eval v3. <span class="src">[S12]</span></p>
<p><b>Expectation from the research (a forecast, not a measurement):</b> the 4B can reach 90% from memory. The 1.7B is likely to reach 70 to 80% without lookup. <span class="src">[S17]</span>
A retrieval backup for the 1.7B is planned only if it falls short <span class="src">[S12]</span>. Earlier forecasts in this project overshot (see V3), so only the benchmark should settle it.</p>
<div class="ph">
<h3 style="margin-top:0">V6 results: to be filled by scripts/benchmark_v6.py</h3>
<p><b>PLACEHOLDER. Empty because V6 is not trained.</b></p>
{table(["Model", "Old score", "New keyword grader", "Fully correct (judged)", "Main fact right (judged)", "Wrong"],
       [["V6 4B, old 200"] + blank, ["V6 4B, eval v3"] + blank, ["V6 1.7B, old 200"] + blank, ["V6 1.7B, eval v3"] + blank],
       "fill", [22, 12, 17, 18, 19, 12])}
{table(["Slice", "4B fully correct", "4B main fact right", "1.7B fully correct", "1.7B main fact right"],
       [[s, "", "", "", ""] for s in ("Eval v1 (50)", "Eval v2 (150)", "v2 core factual (100)", "v2 false premise (30)", "v2 general knowledge (20)", "Eval v3 (200)")],
       "fill", [28, 18, 18, 18, 18])}
<p class="src">Columns match the V5 judged report [S1]. V6 has no hand overrides, so "Old score" stays n/a unless the benchmark reports one.</p>
</div>
"""

    # ---------- sources
    e = "data/eval/reports/"
    sources = [
        ("S1", "ACCURACY_REPORT_V5_JUDGED.md", "Judged V5 tables (set, category, pillar, length), failure analysis, grader changes, margins"),
        ("S2", e + "eval_3way_200_qwen_v1_v2.json", "Base, V1 and V2 scores (local run)"),
        ("S3", e + "eval_summary_v3_both.json", "V3 scores"),
        ("S4", e + "eval_summary_v4_both.json", "V4 scores, stage scores, LoRA settings"),
        ("S5", e + "eval_summary_v5_both.json", "V5 scores, stage scores on eval and dev, calibrated overlay, LoRA settings"),
        ("S6", e + "rescore_v5_grading_v6.json", "V5 rescored with the V6-fixed keyword grader"),
        ("S7", e + "judged_qwen3-4b_v5.json, judged_qwen3-1.7b_v5.json", "Judged totals and category verdicts"),
        ("S8", "README.md; models/lora_qwen2.5-1.5b/adapter_config.json", "V2 recipe, data sizes, base model"),
        ("S9", "scripts/train_colab_v3.py (header); V3_ACCURACY_RESEARCH.md", "V3 recipe and projections"),
        ("S10", "scripts/train_colab_v4.py (header); models/lora_qwen3-*/adapter_config.json", "V4 recipe, base models, selection rule"),
        ("S11", "V5_ACCURACY_RESEARCH.md", "V5 recipe, V4 step-100 diagnosis, leakage statement"),
        ("S12", "PROJECT_CONTEXT.md (V6 sections)", "V6 goal, fact bank, eval v3, datagen run, check, fix, trainer, status"),
        ("S13", "ACCURACY_REPORT.md", "V5 contamination note, dev-probe percentages, GRPO rejection, calibrated score"),
        ("S14", e + "colab_eval_summary_v2.json", "V2 Colab run"),
        ("S15", "data/eval/judge/CALIBRATION.md", "Judge hand-check"),
        ("S16", "dashboard/runs/datacheck_20270101_230004/summary.json", "Gemini Helium sample counts and interval"),
        ("S17", "Project owner's brief for this report, 1 January 2027 (not recorded in a repository file)", "V6.1 running on Colab; 4B / 1.7B accuracy expectation"),
        ("S18", "ACCURACY_REPORT_V4.md", "V4 write-up, including its zero-leakage statement"),
    ]
    p_src = f"""
<div class="page"></div>
<h2>Sources</h2>
<p class="src">Paths are relative to the project folder. Percentages are computed from the counts in these files.
The eval_*_local_verify_*.json files are 5 to 10 question smoke checks per set, too small to report as accuracy, so no number here uses them.</p>
{table(["Ref", "File", "Used for"], [list(s) for s in sources], widths=[7, 48, 45])}
"""

    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        "<title>SRI-LANKA-GPT Accuracy Report, V2 to V6</title>"
        '<meta name="author" content="Shimrith Raj">'
        f"<style>{css}</style></head><body>{p1}{p2}{p3}{p5}{p_v6}{p_src}</body></html>"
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
