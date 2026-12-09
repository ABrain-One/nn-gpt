"""P10 report (rules fixed in P10_protocol.md), printed once at the end. Usage: python3 p10_report.py SESSION_DIR
PRIMARY: A - R and S - R, Welch with 97.5% intervals (Bonferroni for two comparisons). "The backbone upgrade beats the
record" for a cell if its lower bound > 0; then step 2 (forcing the verified backbone into the designer) may be
pre-registered. +1 point if D >= 1.00, with confidence if the lower bound >= 1.00; mean >= 98.17 reported.
Secondary (Welch 95%): A - S. Trainings not run with their settings are excluded and listed."""
import ast
import json
import math
import statistics as st
import sys
from pathlib import Path

V = Path(sys.argv[1]).expanduser()
T975 = {1: 25.452, 2: 6.205, 3: 4.177, 4: 3.495, 5: 3.163, 6: 2.969, 7: 2.841, 8: 2.752, 9: 2.685, 10: 2.634, 11: 2.593,
        12: 2.56, 13: 2.533, 14: 2.51, 15: 2.49, 16: 2.473, 17: 2.458, 18: 2.445, 19: 2.433, 20: 2.423}
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}


def acc(d):
    f = d / "eval_info.json"
    if not f.is_file():
        return None
    p = json.loads(f.read_text())["eval_args"]["prm"]
    p = p if isinstance(p, dict) else ast.literal_eval(p)
    over = json.loads((d / "prm_override.json").read_text())
    return p["accuracy"] * 100 if all(p.get(k) == v for k, v in over.items()) else "excluded"


def welch(a, b, T):
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1
    d = st.mean(a) - st.mean(b)
    t = T[max(1, min(20, int(df)))]
    return d, d - t * se, d + t * se


acc_runs, exc, err = {}, [], []
for run in ("R", "A", "S"):
    vals = []
    for d in sorted((V / run / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
        a = acc(d)
        if a == "excluded":
            exc.append(f"{run}/{d.name}")
        elif a is not None:
            vals.append(a)
        if (d / "error.txt").is_file():
            err.append(f"{run}/{d.name}")
    acc_runs[run] = vals
print("P10 report: backbone upgrade of the pretrained record (EfficientNet-V2-S), training fixed; 1 epoch, CIFAR-10\n")
names = {"R": "record (B3 + B1, 20.14M)", "A": "record, B3 -> V2-S (29.62M)", "S": "V2-S alone (20.19M)"}
for run, v in acc_runs.items():
    print(f"  {run} {names[run]:28s} n={len(v):2d}" + (f" mean {st.mean(v):.2f} sd {st.stdev(v):.2f} min {min(v):.2f} max {max(v):.2f}" if len(v) > 1 else ""))
print(f"  training errors: {err or 'none'}; excluded: {exc or 'none'}")
if all(len(v) > 1 for v in acc_runs.values()):
    print("\nPRIMARY (Welch, 97.5% intervals, Bonferroni for two):")
    for c in ("A", "S"):
        d, lo, hi = welch(acc_runs[c], acc_runs["R"], T975)
        m = st.mean(acc_runs[c])
        print(f"  {c} - R = {d:+.2f} [{lo:+.2f}, {hi:+.2f}] -> {'BEATS the record' if lo > 0 else 'not shown'}; "
              f"+1 point: {'YES' if d >= 1 else 'NO'}; with confidence: {'YES' if lo >= 1 else 'NO'}; mean {m:.2f} >= 98.17: {'YES' if m >= 98.17 else 'NO'}")
    d, lo, hi = welch(acc_runs["A"], acc_runs["S"], T95)
    print(f"\nSecondary (Welch 95%): A - S = {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
