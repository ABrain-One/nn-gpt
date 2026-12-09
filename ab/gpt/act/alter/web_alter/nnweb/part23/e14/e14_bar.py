"""E14 phase 0: the real bar in the NN Dataset (CIFAR-10, acc), read-only, CPU only.

Usage (on .57, venv active, from ~/nn-gpt): nice -n 19 python ~/e13/e14_bar.py [out.csv]
Reads ab.nn.api.data(only_best_accuracy=True, img-classification, cifar-10, acc): best record per network and epoch.
Flags models whose code loads pretrained weights (heuristic on the code; printed, never used to drop silently).
Prints:
  1. top 15 networks at epoch 1 and at epochs <= 50, pretrained and from scratch separately, with lr, batch,
     momentum and transform of that record;
  2. epoch-1 accuracy by batch size and by transform (from scratch only): n, median, 90th percentile, max;
     this tests whether the 1-epoch bar is set by hyperparameters rather than by the architecture.
Writes the from-scratch top 200 at epoch 1 to out.csv (default ~/E13_export/e14_bar_epoch1.csv).
"""
import ast
import json
import re
import sys
from pathlib import Path

import ab.nn.api as api

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "~/E13_export/e14_bar_epoch1.csv").expanduser()
PRE = re.compile(r"pretrained\s*=\s*True|weights\s*=\s*(?!None\b)[A-Za-z_\"']|get_model\(|load_state_dict_from_url|"
                 r"from_pretrained\(|IMAGENET1K|hub\.load\(")

df = api.data(only_best_accuracy=True, task="img-classification", dataset="cifar-10", metric="acc")
print(f"rows {len(df)}, networks {df.nn.nunique()}, epochs {df.epoch.min()}-{df.epoch.max()}")
codes = df.drop_duplicates("nn")[["nn", "nn_code"]]
pre = {r.nn: bool(PRE.search(str(r.nn_code))) for r in codes.itertuples()}
df = df.drop(columns=["nn_code"])
df["pretrained"] = df.nn.map(pre)
df["acc"] = df.accuracy * 100


def prm_of(p):
    if isinstance(p, dict):
        return p
    try:
        return json.loads(p)
    except Exception:
        try:
            return ast.literal_eval(p)
        except Exception:
            return {}


P = df.prm.map(prm_of)
for k in ("lr", "batch", "momentum", "dropout", "transform"):
    df[k] = P.map(lambda d: d.get(k))
print(f"networks flagged pretrained by the code heuristic: {sum(pre.values())} of {len(pre)}\n")


def show(sub, title, n=15):
    s = sub.sort_values("acc", ascending=False).drop_duplicates("nn").head(n)
    print(title)
    for r in s.itertuples():
        print(f"  {r.acc:6.2f}  ep {r.epoch:>3}  lr {r.lr}  batch {r.batch}  mom {r.momentum}  "
              f"tf {r.transform}  {r.nn}")
    print()


for pt, name in ((False, "FROM SCRATCH"), (True, "PRETRAINED (heuristic)")):
    sub = df[df.pretrained == pt]
    show(sub[sub.epoch == 1], f"{name}: top at epoch 1")
    show(sub[sub.epoch <= 50], f"{name}: top at epochs <= 50")

s1 = df[(~df.pretrained) & (df.epoch == 1)]
for col in ("batch", "transform"):
    g = s1.groupby(col).acc
    t = g.agg(n="count", median="median", p90=lambda x: x.quantile(0.9), max="max")
    t = t[t.n >= 20].sort_values("max", ascending=False)
    print(f"From scratch, epoch 1, by {col} (groups with >= 20 networks):")
    print(t.round(2).head(20).to_string())
    print()

top = s1.sort_values("acc", ascending=False).drop_duplicates("nn").head(200)
OUT.parent.mkdir(parents=True, exist_ok=True)
top[["nn", "epoch", "acc", "lr", "batch", "momentum", "dropout", "transform"]].to_csv(OUT, index=False)
print(f"written {OUT}")
