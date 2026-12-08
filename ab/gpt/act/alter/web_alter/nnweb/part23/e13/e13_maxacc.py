"""Best accuracies in the NN Dataset (CIFAR-10, metric acc) against the E13 models (read-only).

Usage (venv active, from ~/nn-gpt): python ~/e13/e13_maxacc.py ~/E13_export
Reads the database through ab.nn.api.data(only_best_accuracy=True, task img-classification, dataset cifar-10,
metric acc) and E13_export/{verify,screen}_trainings.csv. Writes E13_export/max_accuracy.csv and prints:
  1. the highest CIFAR-10 accuracies in the dataset (any epoch, and at epoch 1), with network names;
  2. per E13 network: the dataset's best for that exact network name and for its family (name prefix before the
     first "-", which includes other students' generated variants), at epoch 1 and at any epoch;
     and E13's best single training, best verified mean, and the original's verified mean (all 1 epoch).
Accuracies in percent.
"""
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import ab.nn.api as api

X = Path(sys.argv[1]).expanduser()
df = api.data(only_best_accuracy=True, task="img-classification", dataset="cifar-10", metric="acc")
df = df[["nn", "epoch", "accuracy"]].copy()
df["acc"] = df["accuracy"] * 100
df["fam"] = df["nn"].astype(str).str.split("-").str[0]
print(f"NN Dataset, CIFAR-10, acc: {len(df)} rows, {df.nn.nunique()} networks, epochs {df.epoch.min()}-{df.epoch.max()}\n")

top = df.sort_values("acc", ascending=False).drop_duplicates("nn").head(8)
print("Highest in the dataset, any epoch:")
for r in top.itertuples():
    print(f"  {r.acc:6.2f}  epoch {r.epoch:>3}  {r.nn}")
e1 = df[df.epoch == 1].sort_values("acc", ascending=False).drop_duplicates("nn").head(8)
print("Highest in the dataset at epoch 1:")
for r in e1.itertuples():
    print(f"  {r.acc:6.2f}  {r.nn}")
print()


def best(sub):
    if sub.empty:
        return None, None
    i = sub.acc.idxmax()
    return round(float(sub.acc[i]), 2), int(sub.epoch[i])


ver, scr = defaultdict(list), defaultdict(list)
for f, store in (("verify_trainings.csv", ver), ("screen_trainings.csv", scr)):
    for r in csv.DictReader(open(X / f)):
        if r["accuracy_pct"]:
            store[(r["arm"], r["network"])].append(float(r["accuracy_pct"]))
nets = sorted({n for _, n in scr})
rows = []
for n in nets:
    exact, fam = df[df.nn == n], df[df.fam == n.split("-")[0]]
    e_any, e_any_ep = best(exact)
    e_1, _ = best(exact[exact.epoch == 1])
    f_any, f_any_ep = best(fam)
    f_1, _ = best(fam[fam.epoch == 1])
    ours = [a for (arm, m), v in scr.items() if m == n and arm != "originals" for a in v] + \
           [a for (arm, m), v in ver.items() if m == n and arm != "original" for a in v]
    vmeans = {arm: st.mean(v) for (arm, m), v in ver.items() if m == n and arm != "original"}
    bestarm = max(vmeans, key=vmeans.get) if vmeans else None
    orig = ver.get(("original", n)) or scr.get(("originals", n))
    rows.append({"network": n,
                 "db_exact_best_epoch1": e_1, "db_exact_best_any": e_any, "db_exact_best_any_epoch": e_any_ep,
                 "db_family_best_epoch1": f_1, "db_family_best_any": f_any, "db_family_best_any_epoch": f_any_ep,
                 "db_family_networks": fam.nn.nunique(),
                 "e13_best_single_training": round(max(ours), 2) if ours else None,
                 "e13_best_verified_mean": round(vmeans[bestarm], 2) if bestarm else None,
                 "e13_best_verified_arm": bestarm,
                 "e13_original_mean": round(st.mean(orig), 2) if orig else None})
with open(X / "max_accuracy.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print(f"{'network':17s} {'DB exact e1':>11s} {'DB exact any (ep)':>18s} {'DB family e1':>12s} "
      f"{'DB family any (ep)':>19s} {'E13 best 1x':>11s} {'E13 best mean (arm)':>21s} {'E13 orig':>8s}")
fmt = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
for r in rows:
    print(f"{r['network']:17s} {fmt(r['db_exact_best_epoch1']):>11s} "
          f"{fmt(r['db_exact_best_any']):>11s} ({r['db_exact_best_any_epoch'] or '-':>3}) "
          f"{fmt(r['db_family_best_epoch1']):>12s} {fmt(r['db_family_best_any']):>11s} ({r['db_family_best_any_epoch'] or '-':>3}) "
          f"{fmt(r['e13_best_single_training']):>11s} {fmt(r['e13_best_verified_mean']):>13s} ({r['e13_best_verified_arm'] or '-':>5}) "
          f"{fmt(r['e13_original_mean']):>8s}")
above1 = [r["network"] for r in rows if r["e13_best_single_training"] and r["db_exact_best_epoch1"]
          and r["e13_best_single_training"] > r["db_exact_best_epoch1"]]
print(f"\nE13 best single 1-epoch training above the dataset's best 1-epoch value for the same network: "
      f"{len(above1)} of {len(rows)}: {', '.join(above1)}")
