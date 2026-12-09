"""E14 Gate 1 report (analysis fixed in E14_gate1_protocol; run only after all 55 trainings are finished).
Trainings that did not run under the override (e.g. LEMUR's OOM retry at half batch) are listed and excluded.

Usage: python ~/e13/e14_gate1_report.py ~/E14_gate1_record-vs-top5_1epoch
Reads <run>/synth_nn/B*/eval_info.json (eval_args.prm: accuracy and the hyperparameters actually used).
Prints per run: n, mean, sd, accuracies; flags any training whose lr/batch/momentum/transform differ from what the
run should use (e.g. LEMUR's OOM retry halves the batch). Then per candidate:
  D = mean(<net>_A) - mean(record)   Welch 95% CI  (same training recipe: architecture difference)
  H = mean(<net>_A) - mean(<net>_E)  Welch 95% CI  (record's recipe vs the E13 settings)
and the decision of the protocol (CI of D above 0 / best D >= -2.5 / otherwise).
"""
import ast
import json
import math
import statistics as st
import sys
from pathlib import Path

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}
OUT = Path(sys.argv[1]).expanduser()
order = (OUT / "run_order.txt").read_text().split()
acc, flags = {}, []
for run in order:
    over = json.loads((OUT / run / "run_meta.json").read_text()).get("prm_override")
    vals = []
    for d in sorted((OUT / run / "synth_nn").glob("B*"), key=lambda d: int(d.name[1:])):
        f = d / "eval_info.json"
        if not f.is_file():
            flags.append(f"{run}/{d.name}: no result")
            continue
        prm = json.loads(f.read_text())["eval_args"]["prm"]
        prm = prm if isinstance(prm, dict) else ast.literal_eval(prm)  # dict on .56 (17 Nov), str in E13
        if over:
            diff = {k: prm.get(k) for k in over if prm.get(k) != over[k]}
            if diff:  # not trained under R (e.g. OOM retry at half batch): listed, excluded from D and H
                flags.append(f"{run}/{d.name}: ran with {diff} instead of the override -> excluded "
                             f"(accuracy {prm['accuracy'] * 100:.2f})")
                continue
        vals.append(prm["accuracy"] * 100)
    acc[run] = vals


def welch(a, b):
    ma, mb = st.mean(a), st.mean(b)
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1
    t = T95[max(1, min(20, int(df)))]
    return ma - mb, ma - mb - t * se, ma - mb + t * se


print(f"{'run':20s} {'n':>2s} {'mean':>7s} {'sd':>6s}  accuracies")
for run in order:
    v = acc[run]
    sd = st.stdev(v) if len(v) > 1 else float("nan")
    print(f"{run:20s} {len(v):2d} {st.mean(v) if v else float('nan'):7.2f} {sd:6.2f}  {' '.join(f'{x:.2f}' for x in v)}")
print("\nflags:", "none" if not flags else "")
for f in flags:
    print("  " + f)
print("\nDataset record (best single value, optimistic): 74.66\n")
print(f"{'candidate':16s} {'D = A - record (95% CI)':>30s} {'H = A - E (95% CI)':>30s}")
best = None
for run in order:
    if not run.endswith("_A"):
        continue
    net = run[:-2]
    if len(acc[run]) < 2 or len(acc["record"]) < 2 or len(acc[net + "_E"]) < 2:
        print(f"{net:16s} too few results")
        continue
    d, h = welch(acc[run], acc["record"]), welch(acc[run], acc[net + "_E"])
    best = d if best is None or d[0] > best[0] else best
    print(f"{net:16s} {d[0]:+8.2f} [{d[1]:+7.2f}, {d[2]:+7.2f}]   {h[0]:+8.2f} [{h[1]:+7.2f}, {h[2]:+7.2f}]")
if best:
    beats = [r[:-2] for r in order if r.endswith("_A") and len(acc[r]) > 1 and welch(acc[r], acc["record"])[1] > 0]
    if beats:
        print(f"\nDecision: beats the record model (CI above 0): {', '.join(beats)} -> novelty check, 50-epoch confirmation")
    elif best[0] >= -2.5:
        print(f"\nDecision: closest D {best[0]:+.2f} >= -2.5 -> E14 loop")
    else:
        print(f"\nDecision: closest D {best[0]:+.2f} < -2.5 -> report the gap; E14 aims at the hyperparameter effect H")
