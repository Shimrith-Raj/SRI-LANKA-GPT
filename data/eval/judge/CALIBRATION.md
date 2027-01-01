# Judge calibration (V6 Phase 0, 2027-01-01)

Sample: 29 items drawn (seed 7) from the first V5 judge batches (15 from the 4B, 14 from the 1.7B), listed in `calibration_sample.jsonl`. They were re-graded by hand by Claude Opus, separately from the Sonnet judge.

- CORRECT vs not-CORRECT, which is what judged accuracy uses: **29/29 agree (100%)**.
- Exact verdict: 26/29 agree. All 3 disagreements are PARTIAL vs WRONG, which doesn't change the score:
  - `eval_v2__false_premise__056` (1.7B): the judge said WRONG. The premise is rejected correctly, but the answer says "Vera roti" where it should say kiribath, so PARTIAL would also fit.
  - `eval_v2__false_premise__057` (1.7B): the judge said WRONG. It says "No" but never says lamprais is Burgher, and adds the wrong claim that it is served with kiribath. PARTIAL is arguable.
  - `eval_v2__core_factual__124` (4B): the judge said PARTIAL. One of the two athletes is wrong (Ranatunga was named as an Olympic medallist), so WRONG is arguable.

Conclusion: the judge is fit for the headline "judged" score. Passes with a clear side error are marked PARTIAL, and judged accuracy counts them as fails. The "lenient" figure counts them as passes.
