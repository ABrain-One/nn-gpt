"""E18L report (analysis fixed in E18L_protocol.md). Run once after all 12 trainings.

Usage: python3 e18l_report.py OUT_DIR
Per run n, mean, sd of the accuracy after 50 epochs (eval_info.json; trainings not run with their settings are flagged
and excluded) and the median test accuracy after epochs 1, 2, 5, 10, 20, 50 (training_summary.json). Welch 95% (t table):
  primary:   step1 - e17_2 after 50 epochs ("holds at 50 epochs" if CI > 0)
  secondary: e17_2 - C, step1 - C (architecture, same recipe), step1 - A_record, C - A_record
"""
import ast
import json
import math
import statistics as st
import sys
from pathlib import Path

O = Path(sys.argv[1]).expanduser()
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
acc, curves = {}, {}
for run in (O / "run_order.txt").read_text().split():
    over = json.loads((O / run / "run_meta.json").read_text())["prm_override"]
    vals, cur = [], []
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
        s = d / "training_summary.json"
        if s.is_file():
            ta = json.loads(s.read_text()).get("learning_curves", {}).get("test_accuracy", [])
            cur.append([x * 100 if x <= 1 else x for x in ta])
    acc[run], curves[run] = vals, cur
    pts = []
    for e in (1, 2, 5, 10, 20, 50):
        xs = [c[e - 1] for c in cur if len(c) >= e]
        pts.append(f"e{e} {st.median(xs):.2f}" if xs else f"e{e} -")
    sd = st.stdev(vals) if len(vals) > 1 else float("nan")
    print(f"{run:9s} n {len(vals)} mean {st.mean(vals):6.2f} sd {sd:5.2f}  " + " ".join(f"{x:.2f}" for x in vals)
          + "  | median curve: " + ", ".join(pts))


def welch(a, b):
    va, vb = st.variance(acc[a]) / len(acc[a]), st.variance(acc[b]) / len(acc[b])
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(acc[a]) - 1) + vb ** 2 / (len(acc[b]) - 1)) if se > 0 else 1
    d = st.mean(acc[a]) - st.mean(acc[b])
    t = T95[max(1, min(10, int(df)))]
    return d, d - t * se, d + t * se


d, lo, hi = welch("step1", "e17_2")
print(f"\nPRIMARY: step1 - e17_2 after 50 epochs {d:+.2f} [{lo:+.2f}, {hi:+.2f}] -> "
      f"{'holds at 50 epochs' if lo > 0 else 'not shown at 50 epochs'}")
for a, b in (("e17_2", "C"), ("step1", "C"), ("step1", "A_record"), ("C", "A_record")):
    d, lo, hi = welch(a, b)
    print(f"  {a} - {b:8s} {d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")
