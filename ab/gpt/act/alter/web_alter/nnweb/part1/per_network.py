"""Exp 3 per network: original, base and web side by side.
  trained   = runs with status ok, of the samples (10)
  mean acc  = average accuracy of that arm's trained runs (in %)
  best      = best trained run of that arm (in %)
  diff      = mean of (web - base) over pairs where BOTH trained (in points) -> the number the tests use
Usage: python per_network.py [BASE_RUN WEB_RUN]
"""
import sys
from pathlib import Path

import pandas as pd

R = Path.home() / "web_alter_runs_exp3"
base_dir, web_dir = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else (R / "staged_base", R / "staged_web")
b = pd.read_csv(Path(base_dir) / "eval_results.csv")
w = pd.read_csv(Path(web_dir) / "eval_results.csv")


def arm(df):
    ok = df[df.status == "ok"]
    return pd.DataFrame({"trained": df.groupby("nn").status.apply(lambda s: f"{(s == 'ok').sum()}/{len(s)}"),
                         "mean": ok.groupby("nn").acc.mean() * 100, "best": ok.groupby("nn").acc.max() * 100})


t = arm(b).join(arm(w), lsuffix="_b", rsuffix="_w", how="outer")
if "orig_acc" in b.columns:
    t.insert(0, "original", b.groupby("nn").orig_acc.first() * 100)
m = b.merge(w, on=["nn", "sample"], suffixes=("_b", "_w"))
both = m[(m.status_b == "ok") & (m.status_w == "ok")]
t["pairs"] = both.groupby("nn").size()
t["diff"] = both.groupby("nn").apply(lambda g: ((g.acc_w - g.acc_b) * 100).mean())
t["pairs"] = t["pairs"].fillna(0).astype(int)
t.index = [i.split("-")[0] for i in t.index]
t = t.sort_values("diff", ascending=False, na_position="last")
pd.set_option("display.width", 200)
print(t.round(2).to_string(na_rep="-"))
d = t["diff"].dropna()
print(f"\n{len(d)} networks with a diff | web better {(d > 0).sum()}, worse {(d < 0).sum()} | mean diff {d.mean():+.2f} points")
