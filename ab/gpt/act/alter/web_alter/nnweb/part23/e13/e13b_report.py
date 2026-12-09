"""E13b report (stage 1 and later stages), written before any E13b result was read.

Usage: python3 e13b_report.py STAGE_DIR [E13_DIR]
  STAGE_DIR: retrain_exp_e13b.py output with runs force, own, r18, original (missing runs are skipped).
  E13_DIR:   the E13 folder, for the 1-epoch G of the same networks (optional).

Accuracy per training: LEMUR's eval_info.json accuracy (as in every experiment); the last-epoch test accuracy from the
copied training_summary.json is printed alongside. Rules, per network (pre-registered 16 Nov 2026):
  S1 force - original, S2 force - own, S3 force - r18 (where an r18 candidate exists): difference of means after the
  final epoch with a Welch 95% interval; the rule holds for a network if the interval is above 0. Reported: the number
  of networks where it holds and the mean over networks.
Not rules: 1-epoch (E13 verify, 5 vs 5) vs final G; Spearman rank correlation of the accuracy at epochs 1, 2, 5, 10, 20
with the final epoch; power-law forecast from epochs 1-10; parameters if training_summary records them.
Standard library only. Welch t quantiles from a table for df 1-30 (linear in df), 1.96 above 30.
"""
import json
import math
import statistics as st
import sys
from pathlib import Path

ARMS = ["force", "own", "r18", "original"]
E13RUNS = {"force": "verify_force", "own": "verify_own", "r18": "verify_r18", "original": "originals"}
LADDER = [1, 2, 5, 10, 20]
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]
short = lambda n: n.split("-")[0] if n.count("-") >= 4 else n  # noqa: E731


def t975(df):
    if df >= 30:
        return 1.96 if df > 30 else T975[29]
    lo = max(1, int(math.floor(df)))
    hi = min(30, lo + 1)
    w = df - lo
    return T975[lo - 1] * (1 - w) + T975[hi - 1] * w


def welch(a, b):
    """mean(a) - mean(b) with a Welch 95% interval; None if either has fewer than 2 values."""
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    d = st.mean(a) - st.mean(b)
    se = math.sqrt(va + vb)
    if se == 0:
        return d, d, d
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = t975(df) * se
    return d, d - h, d + h


def pct(x):
    return x * 100 if x is not None and x <= 1.0 else x


def curve(d):
    f = d / "training_summary.json"
    if not f.is_file():
        return None
    t = json.loads(f.read_text())
    c = (t.get("learning_curves") or {}).get("test_accuracy")
    if c is None and t.get("epoch_details"):
        c = [e.get("test_accuracy") for e in t["epoch_details"]]
    return [pct(x) for x in c] if c else None


def params(d):
    f = d / "training_summary.json"
    if not f.is_file():
        return None
    mi = json.loads(f.read_text()).get("model_info") or {}
    for k, v in mi.items():
        if "param" in k.lower() and isinstance(v, (int, float)):
            return v
    return None


def read(run_dir):
    """network -> list of (accuracy, last-epoch accuracy, curve, params)"""
    out = {}
    if not (run_dir / "results.jsonl").is_file():
        return out
    for line in (run_dir / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        d = run_dir / "synth_nn" / f"B{r['B']}"
        f = d / "eval_info.json"
        if not f.is_file():
            continue
        acc = json.loads(f.read_text())["eval_results"]["accuracy"] * 100
        c = curve(d)
        out.setdefault(short(r["nn"]), []).append((acc, c[-1] if c else None, c, params(d)))
    return out


def ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = ranks(a), ranks(b)
    ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else None


def powerlaw_forecast(c, upto=10, target=None):
    """Fit acc(e) = a - b * e^(-k) to epochs 1..upto (grid over k, least squares for a, b); forecast epoch target."""
    pts = [(e + 1, y) for e, y in enumerate(c[:upto]) if y is not None]
    if len(pts) < 4:
        return None
    best = None
    for i in range(1, 301):
        k = i / 100
        xs = [e ** (-k) for e, _ in pts]
        ys = [y for _, y in pts]
        mx, my = st.mean(xs), st.mean(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx == 0:
            continue
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
        a = my - slope * mx
        sse = sum((a + slope * x - y) ** 2 for x, y in zip(xs, ys))
        if best is None or sse < best[0]:
            best = (sse, a, slope, k)
    _, a, slope, k = best
    return a + slope * target ** (-k)


S = Path(sys.argv[1]).expanduser()
E13 = Path(sys.argv[2]).expanduser() if len(sys.argv) > 2 else None
R = {arm: read(S / arm) for arm in ARMS}
nets = sorted(set().union(*[set(v) for v in R.values()]))
epochs = max((len(c) for v in R.values() for xs in v.values() for _, _, c, _ in xs if c), default=0)
print(f"E13b report: {S}\nnetworks: {', '.join(nets)}; final epoch {epochs}\n")

print(f"{'network':16s} {'arm':9s} {'n':>2s} {'mean':>7s} {'sd':>5s} {'last-epoch mean':>16s} {'params':>12s}")
for n in nets:
    for arm in ARMS:
        xs = R[arm].get(n, [])
        if not xs:
            continue
        acc = [x[0] for x in xs]
        last = [x[1] for x in xs if x[1] is not None]
        p = next((x[3] for x in xs if x[3]), None)
        print(f"{n:16s} {arm:9s} {len(acc):2d} {st.mean(acc):7.2f} {st.stdev(acc) if len(acc) > 1 else 0:5.2f} "
              f"{st.mean(last) if last else float('nan'):16.2f} {p if p else '-':>12}")
print()

for rule, other in (("S1", "original"), ("S2", "own"), ("S3", "r18")):
    held, ds = 0, []
    print(f"{rule}: force - {other}, per network (Welch 95%)")
    for n in nets:
        a = [x[0] for x in R["force"].get(n, [])]
        b = [x[0] for x in R[other].get(n, [])]
        w = welch(a, b)
        if w is None:
            print(f"  {n:16s} not computable (force {len(a)}, {other} {len(b)} trainings)")
            continue
        d, lo, hi = w
        ok = lo > 0
        held += ok
        ds.append(d)
        print(f"  {n:16s} {d:+7.2f}  [{lo:+7.2f}, {hi:+7.2f}]  {'holds' if ok else 'does not hold'}")
    if ds:
        print(f"  -> {rule} holds on {held} of {len(ds)} networks; mean over networks {st.mean(ds):+.2f}\n")
    else:
        print(f"  -> {rule}: no network computable\n")

if E13:
    print("(not a rule) G at 1 epoch (E13 verify, 5 vs 5) and at the final epoch (this stage)")
    V = {arm: read(E13 / "verify57" / run) for arm, run in E13RUNS.items()}
    for n in nets:
        o1 = [x[0] for x in V["original"].get(n, [])]
        o50 = [x[0] for x in R["original"].get(n, [])]
        for arm in ("force", "own", "r18"):
            a1 = [x[0] for x in V[arm].get(n, [])]
            a50 = [x[0] for x in R[arm].get(n, [])]
            if a1 and o1 and a50 and o50:
                print(f"  {n:16s} {arm:6s} 1 epoch {st.mean(a1) - st.mean(o1):+7.2f}   final {st.mean(a50) - st.mean(o50):+7.2f}")
    print()

print("(not a rule) Spearman rank correlation of the accuracy at epoch k with the final epoch")
allc = [(n, c) for v in R.values() for n, xs in v.items() for _, _, c, _ in xs if c and len(c) == epochs]
for k in [k for k in LADDER if k < epochs]:
    rho = spearman([c[k - 1] for _, c in allc], [c[-1] for _, c in allc])
    within = [spearman([c[k - 1] for m, c in allc if m == n], [c[-1] for m, c in allc if m == n]) for n in nets]
    within = [w for w in within if w is not None]
    print(f"  epoch {k:2d}: all {len(allc)} trainings rho {rho if rho is None else round(rho, 3)}; "
          f"within networks median {round(st.median(within), 3) if within else None}")
print()

if epochs > 10:
    print("(not a rule) power-law forecast from epochs 1-10 vs the measured final epoch")
    errs = []
    for n, c in allc:
        f = powerlaw_forecast(c, 10, epochs)
        if f is not None:
            errs.append(f - c[-1])
    if errs:
        print(f"  {len(errs)} trainings: mean error {st.mean(errs):+.2f}, mean absolute error "
              f"{st.mean(abs(e) for e in errs):.2f} points")
