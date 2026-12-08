"""Step 3c: forced plan vs the UNCHANGED originals at 2 epochs, rules recorded on 28 Oct before running.
 
Per network (5 trainings of the original vs 5 forced models, one session, interleaved):
  mean_diff = mean(forced) - mean(original); best_diff = max(forced) - max(original)
  (best of 5 vs best of 5 = the advisor's best-of-5 difference with k = n = 5).
Rule 1 (mean): forced beats the original if the mean of mean_diff over the 13 networks has a bootstrap 95% CI
  with lower bound > 0.
Rule 2 (best model): the same for best_diff.
Also: per network, the share of forced models above the original's mean; the single best model of each arm.
Usage (venv active): python ~/thesis_evidence/originals_report.py [~/oracle/e2o]
"""
import json
import random
import statistics as st
import sys
from pathlib import Path
 
A = ["RegNet", "DenseNet", "SqueezeNet", "SwinTransformer", "DPN107"]
B = ["ResNet", "AlexNet", "VGG", "ShuffleNet", "MobileNetV2", "DPN68", "DPN131", "BagNet"]
 
 
def accs(run):
    out = {}
    for line in (run / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        f = run / "synth_nn" / f"B{r['B']}" / "eval_info.json"
        a = json.loads(f.read_text())["eval_results"]["accuracy"] * 100 if r.get("code") and f.exists() else None
        out.setdefault(r["nn"].split("-")[0], []).append((r.get("sample"), a))
    return out
 
 
def boot(d, n=20000, seed=0):
    rng, d = random.Random(seed), list(d)
    m = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return m[int(.025 * n)], m[int(.975 * n)]
 
 
root = Path(sys.argv[1] if len(sys.argv) > 1 else "~/oracle/e2o").expanduser()
F, O = accs(root / "forced"), accs(root / "originals")
for name, X in (("forced", F), ("originals", O)):
    v = [a for xs in X.values() for _, a in xs]
    print(f"{name:9s} trained {sum(a is not None for a in v)}/{len(v)}")
print(f"\n{'part':4s} {'network':16s} {'orig n':>6s} {'orig mean':>9s} {'orig max':>8s} {'forc n':>6s} {'forc mean':>9s} "
      f"{'forc max':>8s} {'mean diff':>9s} {'best diff':>9s} {'forced > orig mean':>18s}")
md, bd, rows = {}, {}, []
for part, nets in (("A", A), ("B", B)):
    for nn in nets:
        o = [a for _, a in O.get(nn, []) if a is not None]
        f = [a for _, a in F.get(nn, []) if a is not None]
        if not o or not f:
            print(f"{part:4s} {nn:16s} missing results (orig {len(o)}, forced {len(f)})")
            continue
        md[nn], bd[nn] = st.mean(f) - st.mean(o), max(f) - max(o)
        above = sum(x > st.mean(o) for x in f)
        print(f"{part:4s} {nn:16s} {len(o):6d} {st.mean(o):9.2f} {max(o):8.2f} {len(f):6d} {st.mean(f):9.2f} {max(f):8.2f} "
              f"{md[nn]:+9.2f} {bd[nn]:+9.2f} {above:>13d} of {len(f)}")
        rows += [(a, "original", nn) for a in o] + [(a, "forced", nn) for a in f]
for label, d in (("Rule 1, mean", md), ("Rule 2, best model", bd)):
    v = list(d.values())
    for part, nets in (("A", A), ("B", B), ("all", A + B)):
        w = [d[n] for n in nets if n in d]
        if w:
            lo, hi = boot(w)
            print(f"{label:18s} {part:3s}: {len(w):2d} networks, mean {st.mean(w):+.2f}, median {st.median(w):+.2f}, "
                  f"positive {sum(x > 0 for x in w)} of {len(w)}, bootstrap 95% CI {lo:+.2f} .. {hi:+.2f}")
    if v:
        lo, _ = boot(v)
        print(f"   -> {label}: {'forced BEATS the original' if lo > 0 else 'NOT shown'} (all networks, CI lower bound {lo:+.2f})\n")
for arm in ("original", "forced"):
    a, _, nn = max(r for r in rows if r[1] == arm)
    print(f"best single model, {arm:8s}: {a:.2f} ({nn})")
