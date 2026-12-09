"""P3 report (protocol P3_protocol.md), printed once at the end. Usage: python3 p3_report.py SESSION_DIR
Per run: n, mean, sd, min, max of the 1-epoch accuracy (trainings not run with their settings are excluded and listed).
PRIMARY (5 comparisons, Bonferroni): D = mean(Vi) - mean(R), Welch 99% CI (= 95% family-wise); Vi "beats the record"
if the lower bound > 0. Goal: "+1 point" if D >= 1.00, "+1 point with confidence" if the 99% lower bound >= 1.00;
mean >= 98.17 (published 97.17 + 1) reported. SECONDARY (descriptive, Welch 95%): V2-V1 (semantic head), V3-V1 (BN
frozen), V4-V1 (early stages frozen), V5-V1 (all three). t quantiles from tables, df rounded down (as e18_decide.py)."""
import ast
import json
import math
import statistics as st
import sys
from pathlib import Path

S = Path(sys.argv[1]).expanduser()
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}
T99 = {1: 63.657, 2: 9.925, 3: 5.841, 4: 4.604, 5: 4.032, 6: 3.707, 7: 3.499, 8: 3.355, 9: 3.250, 10: 3.169,
       11: 3.106, 12: 3.055, 13: 3.012, 14: 2.977, 15: 2.947, 16: 2.921, 17: 2.898, 18: 2.878, 19: 2.861, 20: 2.845}


def prm_of(f):
    p = json.loads(f.read_text())["eval_args"]["prm"]
    return p if isinstance(p, dict) else ast.literal_eval(p)


def welch(a, b, T):
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1
    d = st.mean(a) - st.mean(b)
    t = T[max(1, min(20, int(df)))]
    return d, d - t * se, d + t * se


acc, exc, err = {}, [], 0
for run in (S / "run_order.txt").read_text().split():
    vals = []
    for d in sorted((S / run / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
        err += (d / "error.txt").is_file()
        f = d / "eval_info.json"
        if f.is_file():
            p, over = prm_of(f), json.loads((d / "prm_override.json").read_text())
            if all(p.get(k) == x for k, x in over.items()):
                vals.append(p["accuracy"] * 100)
            else:
                exc.append(f"{run}/{d.name}")
    acc[run] = vals
print("P3 report (record backbones, training fixed to the record's; 1 epoch, CIFAR-10; one session)\n")
for r, v in acc.items():
    if len(v) > 1:
        print(f"  {r:3s} n={len(v):2d} mean {st.mean(v):.2f} sd {st.stdev(v):.2f} min {min(v):.2f} max {max(v):.2f}")
    else:
        print(f"  {r:3s} n={len(v):2d}")
print(f"  training errors: {err}; excluded (not run with their settings): {exc or 'none'}")
print("\nPRIMARY: Vi - R, Welch 99% CI (Bonferroni for 5 comparisons)")
for i in range(1, 6):
    v = f"V{i}"
    if len(acc.get(v, [])) > 1 and len(acc.get("R", [])) > 1:
        d, lo, hi = welch(acc[v], acc["R"], T99)
        print(f"  {v} - R = {d:+.2f} [{lo:+.2f}, {hi:+.2f}]  beats the record: {'YES' if lo > 0 else 'no'};"
              f"  +1 point: {'YES' if d >= 1 else 'no'}; with confidence: {'YES' if lo >= 1 else 'no'};"
              f"  mean {st.mean(acc[v]):.2f} >= 98.17: {'YES' if st.mean(acc[v]) >= 98.17 else 'no'}")
    else:
        print(f"  {v}: not enough trainings")
print("\nSECONDARY (descriptive): Welch 95% CI")
for a, b, what in (("V1", "R", "fractal branch removed"), ("V2", "V1", "semantic head"), ("V3", "V1", "BN statistics frozen"),
                   ("V4", "V1", "early stages frozen"), ("V5", "V1", "all three")):
    if len(acc.get(a, [])) > 1 and len(acc.get(b, [])) > 1:
        d, lo, hi = welch(acc[a], acc[b], T95)
        print(f"  {a} - {b} ({what}) = {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
