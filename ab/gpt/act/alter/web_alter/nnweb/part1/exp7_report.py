"""Exp 7 (find-and-verify loop on the 27 networks of the Exp 3 set): rules pre-registered on 31 Oct before any run.

Phase 1 (find, ~/exp7_d): Qwen3.6-27B changes every network freely (Exp 5 diffs settings, seed 9000, 5 models per
network), trained for 2 epochs with 5 trainings of each original, interleaved, in one session.
Selection (exp7_select.py): per network the best Qwen model, if it is above the network's originals mean; else none.
Phase 2 (verify, ~/exp7_v): each candidate trained 5 more times against 5 new trainings of its original, one session.
Per network n: G(n) = mean(candidate) - mean(original) in phase 2; G(n) = 0 if n has no candidate (the original is
kept). Bst(n) = max(candidate) - max(original) in phase 2, 0 without a candidate.
  Rule 1: the loop improves the networks if the mean of G over all 27 networks has a bootstrap 95% CI (over networks,
          20,000 resamples, seed 0) with a lower bound > 0.
  Rule 2: the same for Bst (best-of-5).
A candidate network without any trained model in phase 2 (candidate or original) gets G = 0 and is listed.
Not rules: phase 1 Qwen vs originals, candidate networks only, the winner's curse (phase 1 advantage vs phase 2
difference), originals of both sessions, best single models.
Usage (venv active): python ~/thesis_evidence/exp7_report.py [~/exp7_d] [~/exp7_v] [~/exp7_runs/candidates.json]
"""
import json
import random
import statistics as st
import sys
from pathlib import Path


def read(run):
    out = {}
    if not (run / "results.jsonl").exists():
        return None
    for line in (run / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        d = run / "synth_nn" / f"B{r['B']}"
        acc = None
        if r.get("code") and (d / "eval_info.json").exists():
            acc = json.loads((d / "eval_info.json").read_text())["eval_results"]["accuracy"] * 100
        out.setdefault(r["nn"], []).append(acc)
    return out


def ok(xs):
    return [x for x in xs or [] if x is not None]


def boot(d, n=20000, seed=0):
    rng, d = random.Random(seed), list(d)
    m = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return m[int(.025 * n)], m[int(.975 * n)]


def line(label, vals):
    if not vals:
        return f"{label}: no values"
    lo, hi = boot(vals)
    return (f"{label}: {len(vals)} networks, mean {st.mean(vals):+.2f}, median {st.median(vals):+.2f}, positive "
            f"{sum(v > 0 for v in vals)}, zero {sum(v == 0 for v in vals)}, negative {sum(v < 0 for v in vals)}, "
            f"bootstrap 95% CI {lo:+.2f} .. {hi:+.2f}")


def stat(xs):
    xs = ok(xs)
    return f"{len(xs):2d} {st.mean(xs):6.2f} {max(xs):6.2f}" if xs else " 0      -      -"


p1 = Path(sys.argv[1] if len(sys.argv) > 1 else "~/exp7_d").expanduser()
p2 = Path(sys.argv[2] if len(sys.argv) > 2 else "~/exp7_v").expanduser()
cj = Path(sys.argv[3] if len(sys.argv) > 3 else "~/exp7_runs/candidates.json").expanduser()
Q1, O1 = read(p1 / "qwen"), read(p1 / "originals")
nets = sorted(set(O1 or {}) | set(Q1 or {}))
short = {n: n.split("-")[0] if n.count("-") >= 4 else n for n in nets}

print(f"phase 1 (find) {p1}")
for name, X in (("originals", O1), ("qwen", Q1)):
    v = [a for xs in (X or {}).values() for a in xs]
    print(f"  {name:9s} trained {len(ok(v))}/{len(v)}")
print(f"\n{'network':16s} {'orig n/mean/max':>17s} {'qwen n/mean/max':>17s} {'qwen-orig':>9s}")
D1 = {}
for n in nets:
    o, q = ok(O1.get(n)), ok((Q1 or {}).get(n))
    if o and q:
        D1[n] = st.mean(q) - st.mean(o)
    print(f"{short[n][:16]:16s} {stat(O1.get(n)):>17s} {stat((Q1 or {}).get(n)):>17s} "
          f"{(f'{D1[n]:+9.2f}' if n in D1 else '        -')}")
print("(not a rule) " + line("phase 1, qwen - originals, mean", list(D1.values())))

if not cj.exists():
    sys.exit("\nno candidates.json yet: run exp7_select.py after phase 1")
C = json.loads(cj.read_text())
Q2, O2 = read(p2 / "candidates"), read(p2 / "originals")
if Q2 is None or O2 is None:
    sys.exit("\nphase 2 not trained yet")
print(f"\nphase 2 (verify) {p2}: candidates for {sum(v['candidate'] is not None for v in C.values())} of {len(C)} networks")
print(f"{'network':16s} {'cand':5s} {'phase1':>6s} {'cand n/mean/max':>17s} {'orig n/mean/max':>17s} {'G':>7s} {'Bst':>7s} "
      f"{'phase1 adv':>10s}")
G, Bst, curse, missing = {}, {}, [], []
for n in sorted(C):
    v = C[n]
    if v["candidate"] is None:
        G[n] = Bst[n] = 0.0
        print(f"{short.get(n, n)[:16]:16s} {'-':5s} {'':>6s} {'':>17s} {'':>17s} {0:+7.2f} {0:+7.2f}   ({v['reason']})")
        continue
    c, o = ok(Q2.get(n)), ok(O2.get(n))
    if not c or not o:
        G[n] = Bst[n] = 0.0
        missing.append(n)
    else:
        G[n], Bst[n] = st.mean(c) - st.mean(o), max(c) - max(o)
        curse.append((v["accuracy"] - v["originals_mean"], G[n]))
    print(f"{short.get(n, n)[:16]:16s} {v['candidate']:5s} {v['accuracy']:6.2f} {stat(Q2.get(n)):>17s} {stat(O2.get(n)):>17s} "
          f"{G[n]:+7.2f} {Bst[n]:+7.2f} {v['accuracy'] - v['originals_mean']:+10.2f}")
if missing:
    print(f"candidate networks without trained models in phase 2 (G = 0): {missing}")

print()
for label, d in (("Rule 1, G (mean), all networks", G), ("Rule 2, Bst (best-of-5), all networks", Bst)):
    vals = list(d.values())
    print(line(label, vals))
    lo, _ = boot(vals)
    print(f"   -> {label}: {'PASSES' if lo > 0 else 'NOT shown'} (CI lower bound {lo:+.2f})")
cn = [n for n in C if C[n]["candidate"] is not None and n not in missing]
print("\n(not a rule) " + line("G, candidate networks only", [G[n] for n in cn]))
if curse:
    adv, ver = zip(*curse)
    print(f"(not a rule) winner's curse: phase 1 advantage of the chosen model {st.mean(adv):+.2f} on average, "
          f"phase 2 mean difference {st.mean(ver):+.2f}; kept {st.mean(ver) / st.mean(adv) * 100:.0f}% of it")
both = [n for n in nets if ok(O1.get(n)) and ok(O2.get(n))]
if both:
    sh = [st.mean(ok(O2[n])) - st.mean(ok(O1[n])) for n in both]
    print(f"(not a rule) originals, phase 2 - phase 1 session: {len(both)} networks, mean {st.mean(sh):+.2f}, "
          f"mean absolute {st.mean(abs(x) for x in sh):.2f}")
def params(run, nn):
    """Parameter count of the first model of nn in run, built on the CPU (None if it cannot be built)."""
    try:
        import importlib.util
        import pandas as pd
        import torch
        for line in (run / "results.jsonl").read_text().splitlines():
            r = json.loads(line) if line.strip() else None
            if r and r["nn"] == nn:
                d = run / "synth_nn" / f"B{r['B']}"
                spec = importlib.util.spec_from_file_location(f"p_{run.name}_{d.name}", d / "new_nn.py")
                m = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(m)
                prm = dict(pd.read_pickle(d / "dataframe.df").get("prm") or {})
                prm.setdefault("lr", 0.01)
                prm.setdefault("momentum", 0.9)
                net = m.Net((1, 3, 32, 32), (10,), prm, torch.device("cpu"))
                return sum(p.numel() for p in net.parameters())
    except Exception:  # noqa: BLE001
        return None
    return None


print("\n(not a rule) parameters, original -> candidate:")
for n in cn:
    po, pc = params(p2 / "originals", n), params(p2 / "candidates", n)
    ratio = f"x{pc / po:.1f}" if po and pc else ""
    print(f"  {short.get(n, n)[:16]:16s} {po if po else '-':>10} -> {pc if pc else '-':>10} {ratio}  G {G[n]:+.2f}")
for name, X in (("phase 2 candidates", Q2), ("phase 2 originals", O2)):
    best = max(((a, n) for n, xs in X.items() for a in ok(xs)), default=None)
    if best:
        print(f"best single model, {name:18s}: {best[0]:.2f} ({short.get(best[1], best[1])})")
