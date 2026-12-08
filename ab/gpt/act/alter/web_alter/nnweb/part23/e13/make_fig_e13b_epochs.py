"""E13b graphs over the epochs, in the style of the lab's per-cycle plots (written before any E13b result was read).

Usage: python make_fig_e13b_epochs.py STAGE_DIR [--vs original|own|r18] [--arm force]
STAGE_DIR is a retrain_exp_e13b.py output (runs force, own, r18, original; each model folder holds the copied
training_summary.json with the per-epoch test accuracy). One figure per network, two panels, plus figures/index.txt:
  top:    test accuracy per epoch: mean over the trainings of the arm and of the comparison with a 95% t-interval
          band (n-1 df), the best training at each epoch, and the best so far (running maximum);
  bottom: difference arm - comparison per epoch: difference of means with a Welch 95% interval band, and the
          difference of the best trainings.
With --maxacc, the NN Dataset's best value for the network (any epoch) is drawn as a black dashed line.
Writes STAGE_DIR/figures/e13b_<network>_<arm>_vs_<comparison>.{pdf,png}. Standard library + matplotlib.
"""
import argparse
import json
import math
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]
COL = {"force": "#c0392b", "own": "#2471a3", "r18": "#d4a017", "small": "#7d8c8e", "original": "#555555"}
short = lambda n: n.split("-")[0] if n.count("-") >= 4 else n  # noqa: E731


def t975(df):
    if df >= 30:
        return 1.96 if df > 30 else T975[29]
    lo = max(1, int(df))
    hi = min(30, lo + 1)
    return T975[lo - 1] * (1 - (df - lo)) + T975[hi - 1] * (df - lo)


def curves(run):
    """network -> list of per-epoch test accuracy curves (%)"""
    out = {}
    f = run / "results.jsonl"
    if not f.is_file():
        return out
    for line in f.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        s = run / "synth_nn" / f"B{r['B']}" / "training_summary.json"
        if not s.is_file():
            continue
        t = json.loads(s.read_text())
        c = (t.get("learning_curves") or {}).get("test_accuracy") or [e.get("test_accuracy") for e in t.get("epoch_details", [])]
        if c and all(x is not None for x in c):
            out.setdefault(short(r["nn"]), []).append([x * 100 if x <= 1 else x for x in c])
    return out


def band(cs):
    n, E = len(cs), min(len(c) for c in cs)
    m = [st.mean(c[e] for c in cs) for e in range(E)]
    if n < 2:
        return m, m, m
    h = [t975(n - 1) * st.stdev(c[e] for c in cs) / math.sqrt(n) for e in range(E)]
    return m, [a - b for a, b in zip(m, h)], [a + b for a, b in zip(m, h)]


def welch_band(a, b):
    E = min(min(len(c) for c in a), min(len(c) for c in b))
    d, lo, hi = [], [], []
    for e in range(E):
        x, o = [c[e] for c in a], [c[e] for c in b]
        dd = st.mean(x) - st.mean(o)
        if len(x) < 2 or len(o) < 2:
            d.append(dd); lo.append(dd); hi.append(dd); continue
        vx, vo = st.variance(x) / len(x), st.variance(o) / len(o)
        se = math.sqrt(vx + vo)
        df = (vx + vo) ** 2 / ((vx ** 2 / (len(x) - 1)) + (vo ** 2 / (len(o) - 1))) if se else 1e9
        h = t975(df) * se
        d.append(dd); lo.append(dd - h); hi.append(dd + h)
    return d, lo, hi


p = argparse.ArgumentParser()
p.add_argument("stage")
p.add_argument("--arm", default="force")
p.add_argument("--vs", default="original")
p.add_argument("--maxacc", default=None, help="max_accuracy.csv from e13_maxacc.py: adds the NN Dataset best line")
a = p.parse_args()
S = Path(a.stage).expanduser()
run_of = lambda name: S / name if (S / name).is_dir() else S / (name + "s")  # noqa: E731  (original/originals)
A, B = curves(run_of(a.arm)), curves(run_of(a.vs))
out = S / "figures"
out.mkdir(exist_ok=True)
db = {}
if a.maxacc:
    import csv
    for r in csv.DictReader(open(Path(a.maxacc).expanduser())):
        v = r.get("db_exact_best_any") or r.get("db_family_best_any")
        ep_ = r.get("db_exact_best_any_epoch") if r.get("db_exact_best_any") else r.get("db_family_best_any_epoch")
        if v:
            db[r["network"]] = (float(v), ep_)
index = []
for net in sorted(set(A) & set(B)):
    ca, cb = A[net], B[net]
    E = min(min(len(c) for c in ca), min(len(c) for c in cb))
    ep = list(range(1, E + 1))
    fig, (t, b) = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    for name, cs in ((a.vs, cb), (a.arm, ca)):
        m, lo, hi = band(cs)
        col = COL.get(name, "#333")
        t.fill_between(ep, lo[:E], hi[:E], color=col, alpha=0.15, lw=0, label=f"{name} 95% CI (n={len(cs)})")
        t.plot(ep, m[:E], "-", color=col, lw=1.8, label=f"{name} mean")
        best = [max(c[e] for c in cs) for e in range(E)]
        t.plot(ep, best, "--", color=col, lw=1, label=f"{name} best")
        so_far = [max(best[: e + 1]) for e in range(E)]
        t.plot(ep, so_far, ":", color=col, lw=1, label=f"{name} best so far")
        t.annotate(f"best {max(best):.2f}", (ep[best.index(max(best))], max(best)), textcoords="offset points",
                   xytext=(0, 6), ha="center", fontsize=8, color=col, fontweight="bold")
    if net in db:
        t.axhline(db[net][0], color="black", lw=1.2, ls=(0, (6, 3)), label=f"NN Dataset best, any epoch ({db[net][0]:.2f}, ep {db[net][1]})")
    t.set_ylabel("test accuracy (%)")
    t.set_title(f"E13b {net}: {a.arm} vs {a.vs}, accuracy per epoch (mean with 95% CI, best, best so far)", fontsize=10)
    t.legend(fontsize=7, ncol=2, frameon=False, loc="lower right")
    t.grid(alpha=0.3)
    d, lo, hi = welch_band(ca, cb)
    b.fill_between(ep, lo, hi, color=COL.get(a.arm, "#333"), alpha=0.15, lw=0, label="mean difference 95% CI (Welch)")
    b.plot(ep, d, "-", color=COL.get(a.arm, "#333"), lw=1.8, label="mean difference")
    bd = [max(c[e] for c in ca) - max(c[e] for c in cb) for e in range(E)]
    b.plot(ep, bd, "--", color="#7b241c", lw=1, label="difference of the best trainings")
    b.axhline(0, color="#555", lw=0.8)
    b.set_xlabel("epoch")
    b.set_ylabel(f"{a.arm} - {a.vs} (points)")
    b.legend(fontsize=7, frameon=False, loc="best")
    b.grid(alpha=0.3)
    fig.tight_layout()
    stem = f"e13b_{net}_{a.arm}_vs_{a.vs}"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    index.append(f"{stem}: {a.arm} n={len(ca)}, {a.vs} n={len(cb)}, epochs {E}; final mean difference {d[-1]:+.2f} "
                 f"[{lo[-1]:+.2f}, {hi[-1]:+.2f}]")
(out / f"index_{a.arm}_vs_{a.vs}.txt").write_text("\n".join(index) + "\n")
print("\n".join(index) if index else "no network with curves in both runs")
