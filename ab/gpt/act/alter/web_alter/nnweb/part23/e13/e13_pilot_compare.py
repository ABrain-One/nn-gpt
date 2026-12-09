"""E13 pilot: compare the arms WITH EACH OTHER per network (absolute 1-epoch accuracy), including networks whose
unchanged original fails LEMUR's checks. Per network and arm: trained models, best and mean accuracy, and the
structural class / parameter count of the best model. Pilot only (dev networks, single trainings).
Usage: python3 e13_pilot_compare.py TRAIN_DIR NAME=GEN_RUN_DIR [NAME=GEN_RUN_DIR ...]"""
import csv
import json
import statistics as st
import sys
from pathlib import Path

T = Path(sys.argv[1]).expanduser()
gens = dict(x.split("=", 1) for x in sys.argv[2:])
GROUP = {"r2_own": "own (free)", "r2_small": "small edits", "r3_cap": "cap (prompt)"}
for k in gens:
    if k.startswith("r2_web"):
        GROUP[k] = "web (chooses)"
    if k.startswith("r3_force"):
        GROUP[k] = "web forced"
res = {}  # network -> group -> [(acc, arm, B, cls, params)]
for name, gdir in list(gens.items()) + [("originals", "")]:
    s = {}
    sp = Path(gdir).expanduser() / "structure.csv" if gdir else None
    if sp and sp.exists():
        s = {int(r["B"]): r for r in csv.DictReader(open(sp))}
    p = T / name / "results.jsonl"
    if not p.exists():
        continue
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        f = T / name / "synth_nn" / f"B{r['B']}" / "eval_info.json"
        if not f.exists():
            continue
        a = json.loads(f.read_text())["eval_results"]["accuracy"] * 100
        meta = s.get(int(r["B"]), {})
        g = "original" if name == "originals" else GROUP.get(name, name)
        res.setdefault(r["nn"], {}).setdefault(g, []).append(
            (a, name, r["B"], meta.get("cls", "-"), meta.get("params", "")))
order = ["original", "small edits", "own (free)", "web (chooses)", "cap (prompt)", "web forced"]
for nn in sorted(res):
    print(f"\n== {nn}")
    for g in order:
        v = res[nn].get(g)
        if not v:
            print(f"   {g:14s} -")
            continue
        best = max(v)
        pr = best[4]
        prs = f"{float(pr) / 1e6:.2f}M" if pr not in ("", None) else "?"
        print(f"   {g:14s} n={len(v):2d}  best {best[0]:6.2f}  mean {st.mean(x[0] for x in v):6.2f}   best model: "
              f"{best[1]} B{best[2]} {best[3]} {prs}")
print("\n== best of each group per network (1 epoch, single trainings)")
print("   " + "network".ljust(12) + "".join(g[:13].rjust(14) for g in order))
for nn in sorted(res):
    print("   " + nn[:12].ljust(12) + "".join(
        (f"{max(res[nn][g])[0]:.2f}" if res[nn].get(g) else "-").rjust(14) for g in order))
