"""PC1 report (analysis fixed in PC1_protocol.md). Standard library only.

Usage: python3 pc1_report.py PRED.csv
Over all trainings: MAE of predicted vs actual best accuracy (points) and mean signed error; Spearman rho of the actual
best accuracy with (a) the prediction, (b) the epoch-2 accuracy, (c) the epoch-1 accuracy; bootstrap 95% CI (2,000
resamples of trainings, random.Random(0)) of rho(prediction) - rho(epoch 2). Groups (E13b network x arm, E18L model;
means of their trainings): Spearman of the group means for the same three signals; within each E13b network (4 arms)
and within E18L (4 models): Spearman of the group means, per block, and the median over blocks. Best epoch: MAE of the
predicted best epoch.
Amendment 2 (22 Nov 15:50): if every prediction is <= 1.5 the predictor answered on the fraction scale; predictions
are then multiplied by 100 for the MAE and the group table (rank statistics are unaffected), and this is printed.
"""
import csv
import random
import statistics as st
import sys
from collections import defaultdict

rows = list(csv.DictReader(open(sys.argv[1])))
for r in rows:
    for k in ("e1", "e2", "actual_best", "pred_best"):
        r[k] = float(r[k])
    for k in ("actual_best_epoch", "pred_best_epoch"):
        r[k] = int(r[k])


def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2
        i = j + 1
    return r


def rho(x, y):
    if len(x) < 3:
        return float("nan")
    rx, ry = rank(x), rank(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


if all(r["pred_best"] <= 1.5 for r in rows):
    print("note: all predictions <= 1.5 (fraction scale); multiplied by 100 for MAE and tables")
    for r in rows:
        r["pred_best"] *= 100
act = [r["actual_best"] for r in rows]
print(f"PC1: {len(rows)} trainings (" + ", ".join(f"{e} {sum(r['exp'] == e for r in rows)}" for e in ("E13b", "E18L"))
      + ")\n")
err = [r["pred_best"] - r["actual_best"] for r in rows]
print(f"MAE predicted - actual best accuracy: {st.mean(abs(e) for e in err):.2f} points (mean signed {st.mean(err):+.2f})")
print(f"MAE predicted - actual best epoch:    {st.mean(abs(r['pred_best_epoch'] - r['actual_best_epoch']) for r in rows):.1f}")
sig = {"prediction": "pred_best", "epoch-2 accuracy": "e2", "epoch-1 accuracy": "e1"}
print("\nSpearman with the actual best accuracy, over trainings:")
for name, k in sig.items():
    print(f"  {name:18s} {rho([r[k] for r in rows], act):+.2f}")
rnd = random.Random(0)
diffs = []
for _ in range(2000):
    s = [rows[rnd.randrange(len(rows))] for _ in rows]
    a = [r["actual_best"] for r in s]
    diffs.append(rho([r["pred_best"] for r in s], a) - rho([r["e2"] for r in s], a))
diffs = sorted(x for x in diffs if x == x)
lo, hi = diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]
d0 = rho([r["pred_best"] for r in rows], act) - rho([r["e2"] for r in rows], act)
print(f"  rho(prediction) - rho(epoch 2) = {d0:+.2f} [{lo:+.2f}, {hi:+.2f}] (bootstrap 95%)")

groups = defaultdict(list)
for r in rows:
    groups[(r["exp"], r["group"], r["arm"])].append(r)
gm = {g: {k: st.mean(r[k] for r in rs) for k in ("e1", "e2", "actual_best", "pred_best")} | {"n": len(rs)}
      for g, rs in groups.items()}
print(f"\nGroups ({len(gm)}; means of their trainings):")
for g in sorted(gm):
    m = gm[g]
    print(f"  {g[0]} {g[1]:16s} {g[2]:8s} n {m['n']}  e1 {m['e1']:6.2f}  e2 {m['e2']:6.2f}  actual best "
          f"{m['actual_best']:6.2f}  predicted {m['pred_best']:6.2f}")
ga = [gm[g]["actual_best"] for g in gm]
print("Spearman with the actual best accuracy, over group means:")
for name, k in sig.items():
    print(f"  {name:18s} {rho([gm[g][k] for g in gm], ga):+.2f}")
blocks = defaultdict(list)
for g in gm:
    blocks[(g[0], g[1]) if g[0] == "E13b" else ("E18L", "all")].append(g)
print("Within blocks (E13b: the 4 arms of one network; E18L: its 4 models), Spearman of group means:")
per = {name: [] for name in sig}
for b, gs in sorted(blocks.items()):
    a = [gm[g]["actual_best"] for g in gs]
    vals = {name: rho([gm[g][k] for g in gs], a) for name, k in sig.items()}
    for name in sig:
        per[name].append(vals[name])
    print(f"  {b[0]} {b[1]:16s} (n {len(gs)}): " + ", ".join(f"{n} {v:+.2f}" for n, v in vals.items()))
print("  median over blocks: " + ", ".join(f"{n} {st.median(x for x in v if x == x):+.2f}" for n, v in per.items()))
