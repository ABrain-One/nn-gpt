"""P11 -> P11c (no training, no printing of accuracies): cells whose Bonferroni lower bound against R is > 0 (the
PRIMARY rule of p11_report.py), at most the 2 with the highest mean, are copied with R into OUT_CELLS for the fresh-session
confirmation. Prints only the names of the winning cells, or NONE. Usage: python3 p11_winners.py SESSION_DIR CELLS_DIR OUT_CELLS"""
import json, math, shutil, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scipy_free_t import tq
import p11_report_core as core

V, CELLS, OUT = (Path(a).expanduser() for a in sys.argv[1:4])
R = core.load(V)
cells = [c for c in R if c != "R" and len(R[c]) > 1]
alpha = 0.05 / max(1, len(cells))
win = []
for c in cells:
    d, lo, hi, _ = core.welch(R[c], R["R"], alpha)
    if lo > 0:
        win.append((st.mean(R[c]), c))
win = [c for _, c in sorted(win, reverse=True)[:2]]
if win:
    OUT.mkdir(parents=True)
    for c in ["R"] + win:
        shutil.copy2(CELLS / f"{c}.py", OUT / f"{c}.py")
print(" ".join(win) if win else "NONE")
