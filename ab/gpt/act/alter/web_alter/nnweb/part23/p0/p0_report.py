"""P0 report (analysis fixed in P0_protocol.md). Run once after all 10 trainings.

Usage: python3 p0_report.py OUT_DIR
Per training: LEMUR's eval_info.json accuracy; trainings that did not run with their settings are listed and excluded.
Reported: n, mean, sd, 95% interval of the mean (t table), min, max, trainings >= 97.17 (the published value), and the
P1 target = P0 mean + 1.00 point (also: published 97.17 + 1.00 = 98.17).
"""
import ast
import json
import math
import statistics as st
import sys
from pathlib import Path

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
V = Path(sys.argv[1]).expanduser() / "record97" / "synth_nn"
vals = []
for d in sorted(V.glob("B*"), key=lambda p: int(p.name[1:])):
    f = d / "eval_info.json"
    if not f.is_file():
        print(f"  {d.name}: no result")
        continue
    p = json.loads(f.read_text())["eval_args"]["prm"]
    p = p if isinstance(p, dict) else ast.literal_eval(p)
    over = json.loads((d / "prm_override.json").read_text())
    if any(p.get(k) != v for k, v in over.items()):
        print(f"  {d.name}: ran with other settings -> excluded ({ {k: p.get(k) for k in over} })")
        continue
    vals.append(p["accuracy"] * 100)
n, m = len(vals), st.mean(vals)
sd = st.stdev(vals)
h = T95[min(9, n - 1)] * sd / math.sqrt(n)
print(f"P0 record97: n {n}, mean {m:.2f}, sd {sd:.2f}, 95% [{m - h:.2f}, {m + h:.2f}], min {min(vals):.2f}, "
      f"max {max(vals):.2f}")
print("  trainings: " + " ".join(f"{x:.2f}" for x in vals))
print(f"  trainings >= 97.17: {sum(x >= 97.17 for x in vals)} of {n}")
print(f"  P1 target (P0 mean + 1.00): {m + 1:.2f}; published 97.17 + 1.00 = 98.17")
