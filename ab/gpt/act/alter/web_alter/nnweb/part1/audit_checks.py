"""Two audit checks on Exp 3 (read-only).
A: which LEMUR row is each network's 'original' (epoch, accuracy, lr, batch) and from how many recorded epoch-1 runs
   the best one was taken.
B: smoke results marked 'infra' (no repair round) that were NOT out-of-memory, e.g. CUDA device-side asserts.
"""
import glob
import json
from pathlib import Path

import pandas as pd

R = Path.home() / "web_alter_runs_exp3"

print("== A: the 'original' row per network")
seen = {}
for f in glob.glob(str(R / "staged_base/synth_nn/B*/dataframe.df")):
    r = pd.read_pickle(f)
    prm = r["prm"] if isinstance(r["prm"], dict) else {}
    seen[r["nn"]] = (r["epoch"], round(float(r["accuracy"]), 4), prm.get("lr"), prm.get("batch"), prm.get("transform"))
try:
    import ab.nn.api as api
    allrows = api.data(task="img-classification", dataset="cifar-10", epoch=1)
    runs = allrows.groupby("nn").size()
except Exception as e:  # noqa: BLE001
    runs = {}
    print(f"   (could not count LEMUR runs: {e})")
print(f"   {'network':20s} epoch  accuracy  lr      batch transform            epoch-1 runs in LEMUR")
for nn, (ep, acc, lr, batch, tr) in sorted(seen.items()):
    print(f"   {nn.split('-')[0]:20s} {ep!s:6s} {acc:<9} {lr!s:7s} {batch!s:5s} {tr!s:20s} {runs.get(nn, '?')}")

print("\n== B: smoke checks marked infra (no repair) that are not out-of-memory")
n = 0
for arm in ("staged_base", "staged_web"):
    for f in glob.glob(str(R / arm / "*/B*/attempts.json")):
        for a in json.loads(Path(f).read_text()):
            if a.get("stage") == "smoke" and a.get("infra") and "out of memory" not in (a.get("error") or "").lower():
                n += 1
                print(f"   {arm:12s} {Path(f).parent.name:5s} {(a.get('error') or '')[:110]}")
print(f"   total: {n}")
