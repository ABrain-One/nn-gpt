"""E16b report (analysis fixed in E16b_protocol.md). Run after all 40 trainings.

Usage: python3 e16b_report.py OUT_DIR
Per run n, mean, sd (trainings not run with their settings are flagged and excluded). Contrasts, Welch 95% (t table):
  architecture | record training  D - A      architecture | e16 training  B - C
  training | record architecture  C - A      training | e16 architecture  B - D
  total                            B - A
Interaction (B - C) - (D - A): normal approximation, descriptive.
Decision: "architecture improves" if both architecture contrasts have CI > 0, "under one training only" if one does,
else "not shown"; the same for the training.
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
N = {"A": "rec_arch__rec_train", "B": "e16_arch__e16_train", "C": "rec_arch__e16_train", "D": "e16_arch__rec_train"}
acc = {}
for k, run in N.items():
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
    acc[k] = vals
    print(f"{k} {run:22s} n {len(vals):2d} mean {st.mean(vals):6.2f} sd {st.stdev(vals):5.2f}  "
          + " ".join(f"{x:.2f}" for x in vals))


def welch(a, b):
    va, vb = st.variance(acc[a]) / len(acc[a]), st.variance(acc[b]) / len(acc[b])
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(acc[a]) - 1) + vb ** 2 / (len(acc[b]) - 1)) if se > 0 else 1
    d = st.mean(acc[a]) - st.mean(acc[b])
    t = T95[max(1, min(20, int(df)))]
    return d, d - t * se, d + t * se


print()
res = {}
for lab, a, b in (("architecture | record training (D-A)", "D", "A"), ("architecture | e16 training   (B-C)", "B", "C"),
                  ("training | record architecture (C-A)", "C", "A"), ("training | e16 architecture   (B-D)", "B", "D"),
                  ("total                          (B-A)", "B", "A")):
    res[a + b] = welch(a, b)
    d, lo, hi = res[a + b]
    print(f"  {lab}  {d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")
i = (st.mean(acc["B"]) - st.mean(acc["C"])) - (st.mean(acc["D"]) - st.mean(acc["A"]))
se = math.sqrt(sum(st.variance(acc[k]) / len(acc[k]) for k in "ABCD"))
print(f"  interaction (B-C)-(D-A), descriptive  {i:+6.2f} [{i - 1.96 * se:+6.2f}, {i + 1.96 * se:+6.2f}]")
for what, x, y in (("architecture", "DA", "BC"), ("training", "CA", "BD")):
    n = (res[x][1] > 0) + (res[y][1] > 0)
    print(f"Decision {what}: " + ("improves (both contrasts CI > 0)" if n == 2 else
                                  "improves under one condition only" if n == 1 else "improvement not shown"))
