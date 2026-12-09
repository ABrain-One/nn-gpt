"""E20c report (analysis fixed in E20_protocol.md). Run once after all trainings. = e19c_report.py (eba14916) with
step3 as the reference and the E20 bases (e20_1, e20_2, ...) as the steps.

Usage: python3 e20c_report.py OUT_DIR
Per run n, mean, sd (trainings not run with their settings are flagged and excluded); Welch 95% (t table):
  primary:   D_final = last E20 base - step3 -> "improves beyond step3" if CI > 0
  steps:     e20_1 - step3, e20_2 - e20_1, ...; number of steps with CI > 0; the arm each step came from
  also:      single trainings above 78.20 (the E19c mean of step3) per run
"""
import ast
import json
import math
import statistics as st
import sys
from pathlib import Path

O = Path(sys.argv[1]).expanduser()
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}
order = (O / "run_order.txt").read_text().split()
acc, arm = {}, {}
for run in order:
    meta = json.loads((O / run / "run_meta.json").read_text())
    over, arm[run] = meta["prm_override"], meta.get("arm", "?")
    vals = []
    for d in sorted((O / run / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
        f = d / "eval_info.json"
        if not f.is_file():
            continue
        p = json.loads(f.read_text())["eval_args"]["prm"]
        p = p if isinstance(p, dict) else ast.literal_eval(p)
        if any(p.get(x) != v for x, v in over.items()):
            print(f"flag: {run}/{d.name} ran with other settings -> excluded")
            continue
        vals.append(p["accuracy"] * 100)
    acc[run] = vals
    print(f"{run:8s} ({arm[run]:3s}) n {len(vals):2d} mean {st.mean(vals):6.2f} sd {st.stdev(vals):5.2f}  "
          + " ".join(f"{x:.2f}" for x in vals))


def welch(a, b):
    va, vb = st.variance(acc[a]) / len(acc[a]), st.variance(acc[b]) / len(acc[b])
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(acc[a]) - 1) + vb ** 2 / (len(acc[b]) - 1)) if se > 0 else 1
    d = st.mean(acc[a]) - st.mean(acc[b])
    t = T95[max(1, min(20, int(df)))]
    return d, d - t * se, d + t * se


steps = [r for r in order if r.startswith("e20_")]
last = steps[-1]
d, lo, hi = welch(last, "step3")
print(f"\nPRIMARY: {last} - step3  {d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}] -> "
      f"{'improves beyond step3' if lo > 0 else 'does not improve beyond step3'}")
print("Steps:")
prev, ok = "step3", 0
for s in steps:
    d, lo, hi = welch(s, prev)
    ok += lo > 0
    print(f"  {s} ({arm[s]}) - {prev}  {d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}] {'CI > 0' if lo > 0 else ''}")
    prev = s
print(f"  steps with CI > 0: {ok} of {len(steps)}")
print("single trainings above 78.20: " + ", ".join(f"{r} {sum(x > 78.20 for x in acc[r])}/{len(acc[r])}" for r in order))
