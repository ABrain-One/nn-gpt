"""Exp 6 (forcing the change Qwen found on the LEMUR DPN networks): rules pre-registered on 31 Oct before any run.

Arms, trained for 2 epochs, interleaved, in one session (retrain_exp.py -> ~/exp6):
  resnet18  forced plan: the body becomes a CIFAR ResNet-18 (what Qwen did in most Exp 5 jobs)
  stages    forced plan: the same 3 blocks, but in 3 stages (widths 32/64/128, strides 1/2/2)
  qwen      Qwen's 15 Exp 5 DPN models (diffs arm), the same code trained again (replication, not a rule)
  originals the unchanged originals, 5 trainings per network
Networks: DPN68, DPN107, DPN131 of LEMUR (near-identical code), 5 models each, generation seed 8000.
For each arm X and network n: d_n = mean(X) - mean(originals) over trained models; D = mean over the 3 networks.
CI: stratified bootstrap (models resampled with replacement within each network and arm), 20,000 resamples, seed 0.
  Rule 1: the ResNet-18 plan beats the originals if the 95% CI of D has a lower bound > 0 and d_n > 0 for all 3.
  Rule 2: the same for the stages plan.
Not rules: best-of-5 differences, resnet18 - stages, qwen vs originals and vs Exp 5, per-network exact permutation
test (5 vs 5), trained per arm, parameters and final feature map per model (torch, CPU), repairs in generation.
Usage (venv active): python ~/thesis_evidence/exp6_report.py [~/exp6] [~/exp6_runs] [~/exp5]
"""
import importlib.util
import itertools
import json
import random
import statistics as st
import sys
from pathlib import Path

NETS = ["DPN68", "DPN107", "DPN131"]
ARMS = ("originals", "resnet18", "stages", "qwen")


def read(run):
    out = []
    for line in (run / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        nn = r["nn"].split("-")[0]
        if nn not in NETS:
            continue
        d = run / "synth_nn" / f"B{r['B']}"
        acc = None
        if r.get("code") and (d / "eval_info.json").exists():
            acc = json.loads((d / "eval_info.json").read_text())["eval_results"]["accuracy"] * 100
        out.append(dict(nn=nn, B=int(r["B"]), acc=acc, code=bool(r.get("code")), dir=d))
    return out


def shape_of(d):
    """(parameters, feature map entering the global pool) of new_nn.py, built on the CPU; None if it cannot be built."""
    try:
        import pandas as pd
        import torch
        spec = importlib.util.spec_from_file_location(f"m_{d.parent.parent.name}_{d.name}", d / "new_nn.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        prm = dict(pd.read_pickle(d / "dataframe.df").get("prm") or {})
        prm.setdefault("lr", 0.01)
        prm.setdefault("momentum", 0.9)
        net = m.Net((1, 3, 32, 32), (10,), prm, torch.device("cpu"))
        seen = []
        for mod in net.modules():
            if isinstance(mod, (torch.nn.AdaptiveAvgPool2d, torch.nn.AvgPool2d)):
                mod.register_forward_pre_hook(lambda _m, inp: seen.append(tuple(inp[0].shape[1:])))
        net.eval()
        with torch.no_grad():
            net(torch.zeros(2, 3, 32, 32))
        return sum(p.numel() for p in net.parameters()), (seen[-1] if seen else None)
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}"


def strat_boot(x, o, n=20000, seed=0):
    """x, o: {net: [acc]}. 95% CI of mean over nets of (mean x - mean o), resampling within each net and arm."""
    rng, nets = random.Random(seed), [k for k in NETS if x.get(k) and o.get(k)]
    vals = []
    for _ in range(n):
        s = 0.0
        for k in nets:
            xs, os_ = x[k], o[k]
            s += sum(rng.choice(xs) for _ in xs) / len(xs) - sum(rng.choice(os_) for _ in os_) / len(os_)
        vals.append(s / len(nets))
    vals.sort()
    return vals[int(.025 * n)], vals[int(.975 * n)]


def perm_p(x, o):
    """Exact one-sided permutation p-value of mean(x) > mean(o)."""
    allv, k, obs = x + o, len(x), st.mean(x) - st.mean(o)
    combos = list(itertools.combinations(range(len(allv)), k))
    hits = sum(1 for c in combos
               if st.mean([allv[i] for i in c]) - st.mean([allv[i] for i in range(len(allv)) if i not in c]) >= obs - 1e-12)
    return hits / len(combos)


root = Path(sys.argv[1] if len(sys.argv) > 1 else "~/exp6").expanduser()
gens = Path(sys.argv[2] if len(sys.argv) > 2 else "~/exp6_runs").expanduser()
exp5 = Path(sys.argv[3] if len(sys.argv) > 3 else "~/exp5").expanduser()
R = {a: read(root / a) for a in ARMS if (root / a / "results.jsonl").exists()}
P = {a: {n: [r["acc"] for r in R[a] if r["nn"] == n and r["acc"] is not None] for n in NETS} for a in R}

print(f"folder {root}")
for a in R:
    print(f"  {a:10s} trained {sum(r['acc'] is not None for r in R[a])}/{len(R[a])}, with code {sum(r['code'] for r in R[a])}")
for g in ("gen_resnet18", "gen_stages"):
    f = gens / g / "results.jsonl"
    if f.exists():
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        att = [json.loads(p.read_text()) for p in (gens / g).glob("*/B*/attempts.json")]
        rep = sum(1 for at in att if len([x for x in at if x.get("stage") == "smoke"]) > 1)
        print(f"  generation {g:13s} jobs {len(rows)}, with code {sum(bool(r.get('code')) for r in rows)}, "
              f"jobs with a repair round {rep}")

print("\nper model: arm network B accuracy parameters feature-map-before-pool")
for a in R:
    for r in sorted(R[a], key=lambda r: (NETS.index(r["nn"]), r["B"])):
        p, fm = shape_of(r["dir"]) if (r["dir"] / "new_nn.py").exists() else (None, "no code")
        acc = f"{r['acc']:6.2f}" if r["acc"] is not None else "  fail"
        print(f"  {a:10s} {r['nn']:7s} B{r['B']:<3d} {acc} {p if p else '-':>10} {fm}")

print(f"\n{'network':8s} " + " ".join(f"{a[:9]:>9s} n/mean/max  " for a in R))
for n in NETS:
    print(f"{n:8s} " + " ".join(f"{len(P[a][n]):2d} {st.mean(P[a][n]):6.2f} {max(P[a][n]):6.2f}  " if P[a][n]
                                else " -      -      -   " for a in R))

O = P.get("originals", {})
for label, arm, rule in (("Rule 1, resnet18 - originals", "resnet18", True), ("Rule 2, stages - originals", "stages", True),
                         ("(not a rule) qwen - originals", "qwen", False)):
    if arm not in P:
        print(f"\n{label}: arm missing")
        continue
    X = P[arm]
    d = {n: st.mean(X[n]) - st.mean(O[n]) for n in NETS if X.get(n) and O.get(n)}
    b = {n: max(X[n]) - max(O[n]) for n in d}
    if not d:
        print(f"\n{label}: no networks with results in both arms")
        continue
    lo, hi = strat_boot(X, O)
    print(f"\n{label}: per network mean diff " + ", ".join(f"{n} {d[n]:+.2f} (p={perm_p(X[n], O[n]):.4f})" for n in d)
          + f"\n   mean over {len(d)} networks {st.mean(d.values()):+.2f}, stratified bootstrap 95% CI {lo:+.2f} .. {hi:+.2f}; "
          f"best-of-5 diff " + ", ".join(f"{n} {b[n]:+.2f}" for n in b))
    if rule:
        ok = len(d) == 3 and lo > 0 and all(v > 0 for v in d.values())
        print(f"   -> {label}: {'PASSES' if ok else 'NOT shown'} (CI lower bound {lo:+.2f}, positive {sum(v > 0 for v in d.values())} of {len(d)})")

if "resnet18" in P and "stages" in P:
    lo, hi = strat_boot(P["resnet18"], P["stages"])
    dd = {n: st.mean(P["resnet18"][n]) - st.mean(P["stages"][n]) for n in NETS if P["resnet18"][n] and P["stages"][n]}
    print(f"\n(not a rule) resnet18 - stages: " + ", ".join(f"{n} {v:+.2f}" for n, v in dd.items())
          + f"; mean {st.mean(dd.values()):+.2f}, CI {lo:+.2f} .. {hi:+.2f}")
if "qwen" in P and (exp5 / "diffs" / "results.jsonl").exists():
    E = {n: [r["acc"] for r in read(exp5 / "diffs") if r["nn"] == n and r["acc"] is not None] for n in NETS}
    print("\n(not a rule) Qwen's DPN models, Exp 5 session vs this session (same code): " + ", ".join(
        f"{n} {st.mean(E[n]):.2f} -> {st.mean(P['qwen'][n]):.2f}" for n in NETS if E[n] and P["qwen"][n]))
for a in R:
    best = max(((r["acc"], r["nn"]) for r in R[a] if r["acc"] is not None), default=None)
    if best:
        print(f"best single model, {a:10s}: {best[0]:.2f} ({best[1]})")
