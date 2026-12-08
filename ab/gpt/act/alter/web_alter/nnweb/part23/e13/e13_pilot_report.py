"""E13 pilot training report (dev networks only; prompt and design decisions, never evidence).
Per network: mean of the originals; per arm and model: 1-epoch accuracy, difference to the originals' mean, structural
class and parameter ratio (structure.csv of the generation run). Per arm: models trained, mean and median difference,
models above the originals' mean, best per network.
Usage: python3 e13_pilot_report.py TRAIN_DIR NAME=GEN_RUN_DIR [NAME=GEN_RUN_DIR ...]"""
import csv
import json
import statistics as st
import sys
from pathlib import Path

T = Path(sys.argv[1]).expanduser()
gens = dict(x.split("=", 1) for x in sys.argv[2:])


def accs(run):
    out = {}
    p = T / run / "results.jsonl"
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        f = T / run / "synth_nn" / f"B{r['B']}" / "eval_info.json"
        if f.exists():
            out[int(r["B"])] = (r["nn"], json.loads(f.read_text())["eval_results"]["accuracy"] * 100)
    return out


orig = {}
for nn, a in accs("originals").values():
    orig.setdefault(nn, []).append(a)
om = {nn: st.mean(v) for nn, v in orig.items()}
print("== originals (1 epoch):", ", ".join(f"{nn} {om[nn]:.2f} (n={len(orig[nn])})" for nn in sorted(om)))
summary = []
for name, gdir in gens.items():
    s = {}
    sp = Path(gdir).expanduser() / "structure.csv"
    if sp.exists():
        s = {int(r["B"]): r for r in csv.DictReader(open(sp))}
    rows = []
    for b, (nn, a) in sorted(accs(name).items()):
        if nn not in om:
            continue
        r = s.get(b, {})
        rows.append((nn, a, a - om[nn], r.get("cls", "?"), r.get("ratio", "")))
    print(f"\n== {name}: {len(rows)} trained")
    for nn, a, d, cl, ra in sorted(rows):
        print(f"   {nn[:12]:12s} {a:6.2f}  d={d:+6.2f}  {cl:11s} x{ra}")
    if rows:
        ds = [d for *_, d, _, _ in [(x[0], x[1], x[2], x[3], x[4]) for x in rows]]
        best = {}
        for nn, a, d, *_ in rows:
            best[nn] = max(best.get(nn, -1e9), d)
        summary.append((name, len(rows), st.mean(ds), st.median(ds), sum(d > 0 for d in ds),
                        st.mean(best.values()), len(best)))
print("\n== summary (difference to the originals' mean of the same network, pp; single 1-epoch trainings)")
print(f"   {'arm':8s} {'n':>3s} {'mean':>7s} {'median':>7s} {'>orig':>6s} {'best/net':>9s} nets")
for name, n, mu, md, pos, b, k in summary:
    print(f"   {name:8s} {n:3d} {mu:+7.2f} {md:+7.2f} {pos:6d} {b:+9.2f} {k:4d}")
