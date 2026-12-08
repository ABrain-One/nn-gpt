"""P8 report (rules fixed in P8_protocol.md), printed once at the end. Usage: python3 p8_report.py ROOT
Stage 1: the 16 settings with both models' accuracy (one training each). Stage 2 (10 each, one session), Welch 95%:
PRIMARY B_tun - A_tun (does the new design beat the record when both are tuned with the same budget; "beats" if the
lower bound > 0). Secondary: B_tun - A_def (against the record as published), A_tun - A_def and B_tun - B_def (what
tuning gives each model), B_def - A_def (as P5/P6). +1 point checks on B_tun - A_def and B_tun - A_tun."""
import ast
import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).expanduser()
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}


def acc(d):
    f = d / "eval_info.json"
    if not f.is_file():
        return None
    p = json.loads(f.read_text())["eval_args"]["prm"]
    p = p if isinstance(p, dict) else ast.literal_eval(p)
    over = json.loads((d / "prm_override.json").read_text())
    return p["accuracy"] * 100 if all(p.get(k) == v for k, v in over.items()) else None


def welch(a, b):
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1
    d = st.mean(a) - st.mean(b)
    t = T95[max(1, min(20, int(df)))]
    return d, d - t * se, d + t * se


S1 = ROOT / "stage1"
S = json.loads((S1 / "settings.json").read_text())
print("P8 report: hyperparameter search, record (A) vs P5 forced design (B); 1 epoch, CIFAR-10\n\nStage 1 (one training each):")
print("  set      lr  batch  mom      A      B")
for i, p in enumerate(S, 1):
    a, b = (acc(S1 / f"{m}_s{i:02d}" / "synth_nn" / "B0") for m in ("A", "B"))
    print(f"  s{i:02d} {p['lr']:8.5f} {p['batch']:5d} {p['momentum']:5.3f} " + " ".join(f"{x:6.2f}" if x is not None else "   -  " for x in (a, b)))
sel = json.loads((ROOT / "stage2" / "selection.json").read_text())
print(f"\nselected: A s{sel['A']['setting']:02d} {sel['A']['prm']}; B s{sel['B']['setting']:02d} {sel['B']['prm']}")
V = ROOT / "stage2"
R = {r: [x for x in (acc(d) for d in sorted((V / r / "synth_nn").glob("B*"))) if x is not None] for r in ("A_def", "A_tun", "B_def", "B_tun")}
print("\nStage 2 (one session, 10 each):")
for r, v in R.items():
    print(f"  {r:6s} n={len(v):2d}" + (f" mean {st.mean(v):.2f} sd {st.stdev(v):.2f} min {min(v):.2f} max {max(v):.2f}" if len(v) > 1 else ""))
if all(len(v) > 1 for v in R.values()):
    d, lo, hi = welch(R["B_tun"], R["A_tun"])
    print(f"\nPRIMARY B_tun - A_tun = {d:+.2f} [{lo:+.2f}, {hi:+.2f}] -> {'B BEATS the record (both tuned)' if lo > 0 else 'not shown'}")
    for x, y in (("B_tun", "A_def"), ("A_tun", "A_def"), ("B_tun", "B_def"), ("B_def", "A_def")):
        d, lo, hi = welch(R[x], R[y])
        extra = f"; +1 point: {'YES' if d >= 1 else 'NO'}, with confidence: {'YES' if lo >= 1 else 'NO'}" if x == "B_tun" and y == "A_def" else ""
        print(f"  {x} - {y} = {d:+.2f} [{lo:+.2f}, {hi:+.2f}]{extra}")
