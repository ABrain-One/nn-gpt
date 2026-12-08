"""E18c report (analysis fixed in E18_protocol.md). Run once after all trainings.

Usage: python3 e18c_report.py OUT_DIR
Per run n, mean, sd (trainings not run with their settings are flagged and excluded); Welch 95% (t table):
  primary:   D_final = last step - e17_2 -> "improves beyond e17_2" if CI > 0
  steps:     step1 - e17_2, step2 - step1, ...; number of steps with CI > 0
  also:      last step - A_record, last step - C; single trainings above 76.55 per run
  claim:     "systematic improvement" only with >= 2 steps, every step CI > 0 and D_final CI > 0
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
acc = {}
for run in order:
    over = json.loads((O / run / "run_meta.json").read_text())["prm_override"]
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
    print(f"{run:10s} n {len(vals):2d} mean {st.mean(vals):6.2f} sd {st.stdev(vals):5.2f}  "
          + " ".join(f"{x:.2f}" for x in vals))


def welch(a, b):
    va, vb = st.variance(acc[a]) / len(acc[a]), st.variance(acc[b]) / len(acc[b])
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(acc[a]) - 1) + vb ** 2 / (len(acc[b]) - 1)) if se > 0 else 1
    d = st.mean(acc[a]) - st.mean(acc[b])
    t = T95[max(1, min(20, int(df)))]
    return d, d - t * se, d + t * se


steps = [r for r in order if r.startswith("step")]
last = steps[-1]
d, lo, hi = welch(last, "e17_2")
final_ok = lo > 0
print(f"\nPRIMARY: {last} - e17_2  {d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}] -> "
      f"{'improves beyond e17_2' if final_ok else 'does not improve beyond e17_2'}")
print("Steps:")
prev, ok = "e17_2", 0
for s in steps:
    d, lo, hi = welch(s, prev)
    ok += lo > 0
    print(f"  {s} - {prev:6s} {d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}] {'CI > 0' if lo > 0 else ''}")
    prev = s
print(f"  steps with CI > 0: {ok} of {len(steps)}")
for ref in ("A_record", "C"):
    d, lo, hi = welch(last, ref)
    print(f"{last} - {ref:8s} {d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")
print("single trainings above 76.55: " + ", ".join(f"{r} {sum(x > 76.55 for x in acc[r])}/{len(acc[r])}" for r in order))
claim = len(steps) >= 2 and ok == len(steps) and final_ok
print("CLAIM: " + ("systematic improvement" if claim else
                   ("one further step" if len(steps) == 1 and final_ok else "no systematic improvement shown")))
