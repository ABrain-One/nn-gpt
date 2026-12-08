"""E13 figure: per-network gain of every arm with Welch 95% intervals, and absolute accuracy against the NN Dataset.

Reads (from the folder given, default: this script's folder) verify_trainings.csv and max_accuracy.csv as written by
e13_export.py and e13_maxacc.py. Writes figures/e13_per_network.{pdf,png}.
(a) Per network with at least one candidate: G = mean(candidate, 5 trainings) - mean(original, 5 trainings) for each
    arm, Welch 95% interval (unequal variances, Welch-Satterthwaite df; same procedure as figs_ci/make_ci_figures.py).
(b) Absolute 1-epoch accuracy: the original's verified mean, the best verified candidate mean (any arm), and the
    NN Dataset's best 1-epoch value for the same network name (family value where the exact name has none).
Usage: python make_fig_e13.py [E13_EXPORT_DIR]   (Python 3 with matplotlib)
"""
import csv
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path(__file__).resolve().parent
ARMS = [("force", "forced web architecture", "#c0392b", "o"), ("own", "LLM's own replacement", "#2471a3", "s"),
        ("small", "small edits (E10 prompt)", "#7d8c8e", "^"), ("r18", "forced ResNet-18", "#d4a017", "D")]


def t_cdf(t, df, n=4000):
    if t == 0:
        return 0.5
    k = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    f = lambda x: k * (1 + x * x / df) ** (-(df + 1) / 2)  # noqa: E731
    h = abs(t) / n
    s = f(0) + f(abs(t)) + sum((4 if i % 2 else 2) * f(i * h) for i in range(1, n))
    return 0.5 + s * h / 3 if t > 0 else 0.5 - s * h / 3


def t_quantile(p, df):
    lo, hi = 0.0, 200.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_cdf(mid, df) < p else (lo, mid)
    return (lo + hi) / 2


def welch(x, o):
    d = st.mean(x) - st.mean(o)
    if len(x) < 2 or len(o) < 2:
        return d, d, d
    vx, vo = st.variance(x) / len(x), st.variance(o) / len(o)
    se = math.sqrt(vx + vo)
    if se == 0:
        return d, d, d
    df = (vx + vo) ** 2 / (vx ** 2 / (len(x) - 1) + vo ** 2 / (len(o) - 1))
    q = t_quantile(0.975, df)
    return d, d - q * se, d + q * se


v = defaultdict(list)
for r in csv.DictReader(open(D / "verify_trainings.csv")):
    if r["accuracy_pct"]:
        v[(r["arm"], r["network"])].append(float(r["accuracy_pct"]))
db = {r["network"]: r for r in csv.DictReader(open(D / "max_accuracy.csv"))}
nets = sorted({n for a, n in v if a != "original"},
              key=lambda n: -max(st.mean(v[(a, n)]) - st.mean(v[("original", n)])
                                 for a, *_ in ARMS if (a, n) in v))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.25, 1]})
x = range(len(nets))
off = {a: (i - 1.5) * 0.18 for i, (a, *_) in enumerate(ARMS)}
for a, label, col, mk in ARMS:
    xs, ds, lo, hi = [], [], [], []
    for i, n in enumerate(nets):
        if (a, n) in v:
            d, l, h = welch(v[(a, n)], v[("original", n)])
            xs.append(i + off[a]); ds.append(d); lo.append(d - l); hi.append(h - d)
    ax1.errorbar(xs, ds, yerr=[lo, hi], fmt=mk, color=col, ms=5, capsize=2, lw=1, label=label)
ax1.axhline(0, color="#555", lw=0.8)
ax1.set_ylabel("gain G over the original\n(points, 1 epoch, Welch 95% CI)")
ax1.set_title("E13: per-network gain of each arm (5 vs 5 verification); networks without any candidate omitted",
              fontsize=10)
ax1.legend(loc="upper right", fontsize=8, frameon=False, ncol=2)
ax1.grid(axis="y", alpha=0.3)

orig = [st.mean(v[("original", n)]) for n in nets]
best = [max(st.mean(v[(a, n)]) for a, *_ in ARMS if (a, n) in v) for n in nets]


def dbval(n):
    r = db.get(n, {})
    for k in ("db_exact_best_epoch1", "db_family_best_epoch1"):
        if r.get(k):
            return float(r[k])
    return None


dbs = [dbval(n) for n in nets]
ax2.plot(x, orig, "o", color="#7d8c8e", ms=5, label="original (verified mean)")
ax2.plot(x, best, "o", color="#c0392b", ms=6, label="best of the four arms (verified mean; maximum over arms, so optimistic)")
ax2.plot([i for i, d in zip(x, dbs) if d is not None], [d for d in dbs if d is not None], "_", color="black",
         ms=14, mew=2, label="NN Dataset best at 1 epoch, same network")
for i in x:
    ax2.plot([i, i], [orig[i], best[i]], color="#c0392b", lw=0.8, alpha=0.5)
ax2.set_ylabel("CIFAR-10 accuracy (%, 1 epoch)")
ax2.legend(loc="lower right", fontsize=8, frameon=False)
ax2.grid(axis="y", alpha=0.3)
ax2.set_xticks(list(x))
ax2.set_xticklabels(nets, rotation=45, ha="right", fontsize=8)
fig.tight_layout()
(D / "figures").mkdir(exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(D / "figures" / f"e13_per_network.{ext}", dpi=200, bbox_inches="tight")
print("networks:", len(nets), "->", D / "figures" / "e13_per_network.pdf")
