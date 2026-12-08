"""P4 report (protocol P4_protocol.md), printed once at the end. Usage: python3 p4_report.py SESSION_DIR P3_SESSION_DIR
Cells: A record + record recipe, B record + E24 recipe (1 epoch), C V1 + record recipe, D V1 + E24 recipe (1 epoch).
(1) V1 vs record: C - A in this session (Welch 95%), and POOLED with P3 (R vs V1): inverse-variance weighted mean of the
    two sessions' differences, 95% normal interval. V1 "confirmed better" if the pooled lower bound > 0, "no loss" if the
    pooled interval includes 0 and its lower bound > -0.30.
(2) Recipe effect: B - A (record) and D - C (V1), Welch 95%.
(3) Interaction: (D - C) - (B - A), 95% normal interval (se from the four cells).
(4) Against the +1 target: D - A and B - A; "+1 point" if D >= 1.00; "with confidence" if the lower bound >= 1.00;
    means >= 98.17 reported. These are RECIPE (+ readout) results, not architecture results.
Trainings not run with their settings are excluded and listed; errors listed. t table as e18_decide.py."""
import ast
import json
import math
import statistics as st
import sys
from pathlib import Path

S, P3 = (Path(a).expanduser() for a in sys.argv[1:3])
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
       21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}


def prm_of(f):
    p = json.loads(f.read_text())["eval_args"]["prm"]
    return p if isinstance(p, dict) else ast.literal_eval(p)


def load(sess, runs):
    acc, exc, err = {}, [], 0
    for run in runs:
        vals = []
        for d in sorted((sess / run / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
            err += (d / "error.txt").is_file()
            f = d / "eval_info.json"
            if f.is_file():
                p, over = prm_of(f), json.loads((d / "prm_override.json").read_text())
                if all(p.get(k) == x for k, x in over.items()):
                    vals.append(p["accuracy"] * 100)
                else:
                    exc.append(f"{sess.name}/{run}/{d.name}")
        acc[run] = vals
    return acc, exc, err


def welch(a, b):
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1
    d = st.mean(a) - st.mean(b)
    t = T95[max(1, min(30, int(df)))]
    return d, d - t * se, d + t * se, se


acc, exc, err = load(S, "ABCD")
p3, exc3, err3 = load(P3, ["R", "V1"])
print("P4 report (2x2: architecture record/V1 x recipe record/E24-1ep; 1 epoch, CIFAR-10; one session)\n")
names = {"A": "record + record recipe", "B": "record + E24 recipe (1 ep)", "C": "V1 + record recipe",
         "D": "V1 + E24 recipe (1 ep)"}
for k in "ABCD":
    v = acc[k]
    if len(v) > 1:
        print(f"  {k} {names[k]:28s} n={len(v):2d} mean {st.mean(v):.2f} sd {st.stdev(v):.2f} min {min(v):.2f} max {max(v):.2f}")
    else:
        print(f"  {k} {names[k]:28s} n={len(v):2d}")
print(f"  training errors: {err}; excluded: {exc or 'none'}")
ok = all(len(acc[k]) > 1 for k in "ABCD")
if not ok:
    sys.exit("not enough trainings in a cell")
print("\n(1) V1 vs record")
d, lo, hi, se4 = welch(acc["C"], acc["A"])
print(f"  this session C - A = {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
d3, lo3, hi3, se3 = welch(p3["V1"], p3["R"])
print(f"  P3 session V1 - R = {d3:+.2f} [{lo3:+.2f}, {hi3:+.2f}]")
w4, w3 = 1 / se4 ** 2, 1 / se3 ** 2
dp = (w4 * d + w3 * d3) / (w4 + w3)
sp = math.sqrt(1 / (w4 + w3))
lp, hp = dp - 1.96 * sp, dp + 1.96 * sp
verdict = "CONFIRMED BETTER" if lp > 0 else ("NO LOSS (same accuracy, fewer parameters)" if lp > -0.30 else "not shown")
print(f"  POOLED (inverse-variance) = {dp:+.2f} [{lp:+.2f}, {hp:+.2f}]  -> {verdict}")
print("\n(2) Recipe effect (E24 recipe squeezed into 1 epoch)")
for a, b, what in (("B", "A", "on the record"), ("D", "C", "on V1")):
    d, lo, hi, _ = welch(acc[a], acc[b])
    print(f"  {a} - {b} ({what}) = {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
print("\n(3) Interaction (does the recipe help V1 more than the record?)")
m = {k: st.mean(acc[k]) for k in "ABCD"}
v = {k: st.variance(acc[k]) / len(acc[k]) for k in "ABCD"}
it = (m["D"] - m["C"]) - (m["B"] - m["A"])
sit = math.sqrt(sum(v.values()))
print(f"  (D - C) - (B - A) = {it:+.2f} [{it - 1.96 * sit:+.2f}, {it + 1.96 * sit:+.2f}]")
print("\n(4) Against the +1 target (recipe results, not architecture results)")
for a in ("B", "D"):
    d, lo, hi, _ = welch(acc[a], acc["A"])
    print(f"  {a} - A = {d:+.2f} [{lo:+.2f}, {hi:+.2f}]  +1 point: {'YES' if d >= 1 else 'no'}; with confidence: "
          f"{'YES' if lo >= 1 else 'no'}; mean {m[a]:.2f} >= 98.17: {'YES' if m[a] >= 98.17 else 'no'}")
