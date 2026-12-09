"""E17c report (analysis fixed in E17c_protocol.md). Run after all 40 trainings.

Usage: python3 e17c_report.py OUT_DIR
Per run n, mean, sd (trainings not run with their settings are flagged and excluded); Welch 95% (t table):
  replication (architecture, identical training): e17_2 - C, e17_1 - C  -> "replicated" if CI > 0
  headline (same session):                        e17_2 - A, e17_1 - A, C - A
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
acc = {}
for run in (O / "run_order.txt").read_text().split():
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
    print(f"{run:26s} n {len(vals):2d} mean {st.mean(vals):6.2f} sd {st.stdev(vals):5.2f}  " + " ".join(f"{x:.2f}" for x in vals))


def welch(a, b):
    va, vb = st.variance(acc[a]) / len(acc[a]), st.variance(acc[b]) / len(acc[b])
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(acc[a]) - 1) + vb ** 2 / (len(acc[b]) - 1)) if se > 0 else 1
    d = st.mean(acc[a]) - st.mean(acc[b])
    t = T95[max(1, min(20, int(df)))]
    return d, d - t * se, d + t * se


C, A = "C_record_arch_new_recipe", "A_record"
print("\nReplication (architecture, identical training):")
for r in ("e17_2", "e17_1"):
    d, lo, hi = welch(r, C)
    print(f"  {r} - C   {d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]  -> {'replicated' if lo > 0 else 'not replicated'}")
print("Headline (same session, against the record as is):")
for r in ("e17_2", "e17_1", C):
    d, lo, hi = welch(r, A)
    print(f"  {r} - A   {d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")
n = sum(x > 74.66 for r in ("e17_1", "e17_2") for x in acc[r])
print(f"single trainings above 74.66: e17_1 {sum(x > 74.66 for x in acc['e17_1'])}/10, e17_2 "
      f"{sum(x > 74.66 for x in acc['e17_2'])}/10, C {sum(x > 74.66 for x in acc[C])}/10, A {sum(x > 74.66 for x in acc[A])}/10")
