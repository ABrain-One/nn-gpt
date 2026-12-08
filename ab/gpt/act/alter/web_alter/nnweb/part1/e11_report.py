"""E11 report (rules pre-registered 4 Nov, 01:50; this script written 4 Nov before the training started).
Per network n: d_web(n) = mean(web) - mean(original), d_own(n) = mean(own) - mean(original), over trained models.
Bootstrap 95% CI over networks (20,000 resamples, seed 0).
  Rule 1 (web blocks help): mean of d_web over the networks has a CI lower bound > 0.
  Rule 2 (web beats own knowledge): mean of d_web(n) - d_own(n) over the networks with both has a CI lower bound > 0.
Not rules: own vs original; best-of-5 differences (max - max); trained counts; implementation check (the block's
class name occurs more often in the model than in its original); per-network values.
Usage (venv active): python e11_report.py [~/E11_qwen38_forced-block_web-vs-own-vs-original_10nets]"""
import csv
import json
import random
import statistics as st
import sys
from pathlib import Path

E = Path(sys.argv[1] if len(sys.argv) > 1 else "~/E11_qwen38_forced-block_web-vs-own-vs-original_10nets").expanduser()
T = E / "training"


def read(run):
    out = {}
    for line in (run / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        d = run / "synth_nn" / f"B{r['B']}"
        acc = None
        if r.get("code") and (d / "eval_info.json").exists():
            acc = json.loads((d / "eval_info.json").read_text())["eval_results"]["accuracy"] * 100
        out.setdefault(r["nn"], []).append((acc, d))
    return out


def ok(xs):
    return [a for a, _ in xs or [] if a is not None]


def boot(d, n=20000, seed=0):
    rng, d = random.Random(seed), list(d)
    m = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return m[int(.025 * n)], m[int(.975 * n)]


def line(label, vals):
    lo, hi = boot(vals)
    return (f"{label}: {len(vals)} networks, mean {st.mean(vals):+.2f}, median {st.median(vals):+.2f}, positive "
            f"{sum(v > 0 for v in vals)}, negative {sum(v < 0 for v in vals)}, bootstrap 95% CI {lo:+.2f} .. {hi:+.2f}"), lo


def implemented(d, cls):
    name = cls.replace("nn.", "", 1)
    new, orig = d / "new_nn.py", next(iter(sorted(d.glob("original_*.py"))), None)
    if not new.exists() or orig is None:
        return None
    return new.read_text().count(name) > orig.read_text().count(name)


blocks = {r["nn"]: r for r in csv.DictReader(open(E / "inputs" / "blocks.csv"))}
W, O, G = read(T / "web"), read(T / "own"), read(T / "originals")
print(f"E11 report  {E}")
for name, X in (("web", W), ("own", O), ("originals", G)):
    v = [a for xs in X.values() for a, _ in xs]
    print(f"  {name:9s} trained {sum(a is not None for a in v)}/{len(v)}")
print(f"\n{'network':18s} {'web block':22s} {'own block':18s} {'orig mean/max':>14s} {'web mean/max':>13s} "
      f"{'own mean/max':>13s} {'d_web':>7s} {'d_own':>7s} {'web-own':>8s} {'impl web/own':>12s}")
dw, do, diff, bw, bo = {}, {}, {}, {}, {}
for nn in sorted(blocks):
    b, g, w, o = blocks[nn], ok(G.get(nn)), ok(W.get(nn)), ok(O.get(nn))
    f = lambda xs: f"{st.mean(xs):6.2f}/{max(xs):6.2f}" if xs else "      -      "
    if g and w:
        dw[nn], bw[nn] = st.mean(w) - st.mean(g), max(w) - max(g)
    if g and o:
        do[nn], bo[nn] = st.mean(o) - st.mean(g), max(o) - max(g)
    if nn in dw and nn in do:
        diff[nn] = dw[nn] - do[nn]
    iw = [implemented(dd, b["web_block"]) for a, dd in W.get(nn, []) if a is not None]
    io = [implemented(dd, b["own_block"]) for a, dd in O.get(nn, []) if a is not None] if b["own_block"] != "-" else []
    s = lambda v: f"{v:+7.2f}" if v is not None else "      -"
    print(f"{nn.split('-')[0][:18]:18s} {b['web_block'][:22]:22s} {b['own_block'][:18]:18s} {f(g):>14s} {f(w):>13s} "
          f"{f(o):>13s} {s(dw.get(nn))} {s(do.get(nn))} {s(diff.get(nn)):>8s} "
          f"{sum(x is True for x in iw)}/{len(iw)} {sum(x is True for x in io)}/{len(io)}")
print()
txt, lo = line("Rule 1, d_web (web - original, mean)", list(dw.values()))
print(txt + f"\n   -> Rule 1: {'PASSES' if lo > 0 else 'FAILS'} (CI lower bound {lo:+.2f})")
txt, lo = line("Rule 2, d_web - d_own (mean)", list(diff.values()))
print(txt + f"\n   -> Rule 2: {'PASSES' if lo > 0 else 'FAILS'} (CI lower bound {lo:+.2f})")
print()
print("(not a rule) " + line("d_own (own - original, mean)", list(do.values()))[0])
print("(not a rule) " + line("best-of-5, web - original", list(bw.values()))[0])
print("(not a rule) " + line("best-of-5, own - original", list(bo.values()))[0])
same = [nn for nn in diff if blocks[nn]["same"] == "True"]
if same:
    print(f"(not a rule) web and own block identical for: {', '.join(n.split('-')[0] for n in same)}; Rule 2 without them: "
          + line("d_web - d_own", [v for k, v in diff.items() if k not in same])[0])
for name, X in (("web", W), ("own", O), ("originals", G)):
    v = [a for xs in X.values() for a in ok(xs)]
    if v:
        print(f"best single model, {name:9s}: {max(v):.2f}")
