"""E13 dev set (prompt tuning only, never evidence): LEMUR img-classification/cifar-10 networks whose family is NOT
among the 27 networks of E9-E12. Picks K families deterministically (random.Random(13) over the sorted list), the best
LEMUR entry of each, and writes OUT/set_dev.csv (column nn, as set_exp7.csv) and OUT/dev_candidates.csv (all).
Usage (from ~/nn-gpt, venv active): python e13_devset.py SET_27 OUT [K]"""
import random
import sys
from pathlib import Path

import pandas as pd

import ab.nn.api as api


def fam(nn):
    return str(nn).split("-")[0]


set27, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
k = int(sys.argv[3]) if len(sys.argv) > 3 else 5
out.mkdir(parents=True, exist_ok=True)
main = {fam(n) for n in pd.read_csv(set27)["nn"]}
d = api.data(only_best_accuracy=True, task="img-classification", dataset="cifar-10")
if "epoch" in d.columns:
    d = d[d.epoch == 1]
d = d[d.nn_code.notna() & d.accuracy.notna()].drop_duplicates("nn")
d["fam"] = d.nn.map(fam)
d = d[~d.fam.isin(main)]
best = d.sort_values("accuracy", ascending=False).drop_duplicates("fam").sort_values("fam")
best[["nn", "fam", "accuracy"]].to_csv(out / "dev_candidates.csv", index=False)
fams = sorted(best.fam)
pick = sorted(random.Random(13).sample(fams, min(k, len(fams))))
sel = best[best.fam.isin(pick)]
sel[["nn"]].to_csv(out / "set_dev.csv", index=False)
print(f"main families {len(main)}; other families {len(fams)}; dev set: "
      + ", ".join(f"{r.nn} ({r.accuracy:.3f})" for r in sel.itertuples()))
