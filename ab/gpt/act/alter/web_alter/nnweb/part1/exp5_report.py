"""Exp 5 (Qwen3.6-27B, advisor's edit format + few-shot diffs): rules pre-registered on 30 Oct before any generation.

Three arms trained for 2 epochs, interleaved, in one session (retrain_exp.py -> ~/exp5): diffs (no note),
diffs_knowledge (the verified step 3b change as a note), originals (the unchanged originals, trained again).
Per network, over trained models: mean and best (max of 5). Bootstrap 95% CI over the 13 networks (20,000, seed 0).
  Rule 1: diffs_knowledge beats the originals if the CI of mean(knowledge) - mean(original) has a lower bound > 0.
  Rule 2: the same for max(knowledge) - max(original) (best-of-5 vs best-of-5).
  Rule 3: the note helps if the CI of mean(knowledge) - mean(diffs) has a lower bound > 0.
Not rules: diffs vs originals, parts A and B, trained per arm, how many knowledge jobs implement the note (step 3b
regex check), CPU-fallback smoke tests and repairs (from the generation folders), the step 3c forced arm (another
session, descriptive only).
Usage (venv active): python ~/thesis_evidence/exp5_report.py [~/exp5] [~/exp5_runs] [~/oracle/e2o]
"""
import json
import random
import re
import statistics as st
import sys
from pathlib import Path

A = ["RegNet", "DenseNet", "SqueezeNet", "SwinTransformer", "DPN107"]
B = ["ResNet", "AlexNet", "VGG", "ShuffleNet", "MobileNetV2", "DPN68", "DPN131", "BagNet"]
ARMS = ("originals", "diffs", "diffs_knowledge")
RELU = re.compile(r"\bReLU6?\b|\brelu6?_?\b")
SILU = re.compile(r"\bSiLU\b|\bsilu\b")


# ---- implementation check: identical to forced_report.py (md5 c22004443731fbe869791e981d2bb30b) ----
def k_is(args, k):
    return bool(re.search(rf"kernel_size\s*=\s*\(?{k}\b", args)) or (
        "kernel_size" not in args and len([a for a in args.split(",") if a.strip()]) >= 3
        and args.split(",")[2].strip().strip("()").split(",")[0].strip() == str(k))


def implemented(nn, new, ref):
    """'yes' / 'partial' / 'no' / '?' (no code)."""
    if not new or not ref:
        return "?"
    cnt = lambda p, s: len(re.findall(p, s))  # noqa: E731
    new, ref = re.sub(r"#.*", "", new), re.sub(r"#.*", "", ref)  # comments do not count
    if nn == "DenseNet":
        up, down = cnt(r"AvgPool2d", new) > cnt(r"AvgPool2d", ref), cnt(r"MaxPool2d", new) < cnt(r"MaxPool2d", ref)
        return "yes" if up and down else "partial" if up or down else "no"
    if nn == "SqueezeNet":
        k7 = lambda s: sum(k_is(x, 7) for x in re.findall(r"Conv2d\(([^)]*)\)", s))  # noqa: E731
        return "yes" if k7(new) < k7(ref) else "no" if k7(ref) else "?"
    if nn == "SwinTransformer":
        return "yes" if cnt(r"PatchMergingV2", new) > cnt(r"PatchMergingV2", ref) else "no"
    if nn == "DPN107":
        g = r"groups\s*=\s*(?!1\b)\w+"
        return "yes" if cnt(g, ref) and not cnt(g, new) else "partial" if cnt(g, new) < cnt(g, ref) else "no"
    init = r"nonlinearity\s*=\s*['\"]relu['\"]"  # kaiming init argument, not an activation
    new, ref = re.sub(init, "", new), re.sub(init, "", ref)
    added, left = cnt(SILU, new) > cnt(SILU, ref), cnt(RELU, new)
    return "yes" if added and left == 0 else "partial" if added else "no"
# ----------------------------------------------------------------------------------------------------


def read(run):
    """[{nn, sample, B, acc (points or None), code (bool), impl}]"""
    out = []
    for line in (run / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        d = run / "synth_nn" / f"B{r['B']}"
        acc = None
        if r.get("code") and (d / "eval_info.json").exists():
            acc = json.loads((d / "eval_info.json").read_text())["eval_results"]["accuracy"] * 100
        nn = r["nn"].split("-")[0]
        new = (d / "new_nn.py").read_text(errors="replace") if (d / "new_nn.py").exists() else None
        orig = sorted(d.glob("original_*.py"))
        impl = implemented(nn, new, orig[0].read_text(errors="replace")) if orig else "?"
        out.append(dict(nn=nn, sample=r.get("sample"), B=int(r["B"]), acc=acc, code=bool(r.get("code")), impl=impl))
    return out


def boot(d, n=20000, seed=0):
    rng, d = random.Random(seed), list(d)
    m = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return m[int(.025 * n)], m[int(.975 * n)]


def per_net(rows):
    o = {}
    for r in rows:
        if r["acc"] is not None:
            o.setdefault(r["nn"], []).append(r["acc"])
    return o


def gen_stats(gen):
    """From a generation folder: jobs, with code, smoke passed, repairs used, CPU-fallback smoke tests."""
    rows = [json.loads(x) for x in (gen / "results.jsonl").read_text().splitlines() if x.strip()]
    att = [json.loads(p.read_text()) for p in gen.glob("*/B*/attempts.json")]
    smokes = [a for at in att for a in at if a.get("stage") == "smoke"]
    repaired = sum(1 for at in att if len([a for a in at if a.get("stage") == "smoke"]) > 1)
    return (f"jobs {len(rows)}, with code {sum(bool(r.get('code')) for r in rows)}, smoke tests {len(smokes)} "
            f"(passed {sum(bool(a.get('ok')) for a in smokes)}, on CPU after GPU OOM {sum(a.get('cpu_fallback') is True for a in smokes)}, "
            f"OOM without fallback result {sum(a.get('cpu_fallback') in ('timeout', 'crash') for a in smokes)}), "
            f"jobs with a repair round {repaired}")


root = Path(sys.argv[1] if len(sys.argv) > 1 else "~/exp5").expanduser()
gens = Path(sys.argv[2] if len(sys.argv) > 2 else "~/exp5_runs").expanduser()
step3c = Path(sys.argv[3] if len(sys.argv) > 3 else "~/oracle/e2o").expanduser()
R = {arm: read(root / arm) for arm in ARMS}
P = {arm: per_net(R[arm]) for arm in ARMS}

print(f"folder {root}")
for arm in ARMS:
    print(f"  {arm:15s} trained {sum(r['acc'] is not None for r in R[arm])}/{len(R[arm])}")
for arm in ARMS[1:]:
    if (gens / arm / "results.jsonl").exists():
        print(f"  generation {arm:15s} {gen_stats(gens / arm)}")

print(f"\n{'part':4s} {'network':16s} " + " ".join(f"{a[:10]:>10s} n/mean/max" for a in ARMS)
      + f" {'K-O mean':>8s} {'K-O best':>8s} {'K-D mean':>8s} {'D-O mean':>8s} {'D-O best':>8s} {'note in code':>12s}")
KO_m, KO_b, KD_m, DO_m, DO_b = {}, {}, {}, {}, {}
for part, nets in (("A", A), ("B", B)):
    for nn in nets:
        o, d, k = (P[a].get(nn, []) for a in ARMS)
        cells = " ".join(f"{len(x):3d} {st.mean(x):6.2f} {max(x):6.2f}  " if x else "  -      -      -   " for x in (o, d, k))
        if o and k:
            KO_m[nn], KO_b[nn] = st.mean(k) - st.mean(o), max(k) - max(o)
        if k and d:
            KD_m[nn] = st.mean(k) - st.mean(d)
        if o and d:
            DO_m[nn], DO_b[nn] = st.mean(d) - st.mean(o), max(d) - max(o)
        impl = [r["impl"] for r in R["diffs_knowledge"] if r["nn"] == nn]
        f = lambda dct: f"{dct[nn]:+8.2f}" if nn in dct else "       -"  # noqa: E731
        print(f"{part:4s} {nn:16s} {cells} {f(KO_m)} {f(KO_b)} {f(KD_m)} {f(DO_m)} {f(DO_b)} "
              f"{sum(i == 'yes' for i in impl):>4d} of {len(impl)}")

print()
for label, dct, rule in (("Rule 1, knowledge - originals, mean", KO_m, True),
                         ("Rule 2, knowledge - originals, best", KO_b, True),
                         ("Rule 3, knowledge - diffs, mean", KD_m, True),
                         ("(not a rule) diffs - originals, mean", DO_m, False),
                         ("(not a rule) diffs - originals, best", DO_b, False)):
    for part, nets in (("A", A), ("B", B), ("all", A + B)):
        w = [dct[n] for n in nets if n in dct]
        if w:
            lo, hi = boot(w)
            print(f"{label:38s} {part:3s}: {len(w):2d} networks, mean {st.mean(w):+.2f}, median {st.median(w):+.2f}, "
                  f"positive {sum(x > 0 for x in w)} of {len(w)}, bootstrap 95% CI {lo:+.2f} .. {hi:+.2f}")
    if rule and dct:
        lo, _ = boot(list(dct.values()))
        print(f"   -> {label}: {'PASSES' if lo > 0 else 'NOT shown'} (all networks, CI lower bound {lo:+.2f})")
    print()

impl = [r["impl"] for r in R["diffs_knowledge"]]
impl_d = [r["impl"] for r in R["diffs"]]
print(f"note implemented (step 3b regex check): knowledge arm yes {impl.count('yes')}, partial {impl.count('partial')}, "
      f"no {impl.count('no')}, no code {impl.count('?')} of {len(impl)}; diffs arm (same change by itself) yes "
      f"{impl_d.count('yes')}, partial {impl_d.count('partial')} of {len(impl_d)}")
y = {}
for r in R["diffs_knowledge"]:
    if r["impl"] == "yes" and r["acc"] is not None:
        y.setdefault(r["nn"], []).append(r["acc"])
yo = [st.mean(v) - st.mean(P["originals"][n]) for n, v in y.items() if n in P["originals"]]
if yo:
    print(f"(not a rule) knowledge models that implement the note, vs originals: {sum(map(len, y.values()))} models, "
          f"{len(yo)} networks, mean over networks {st.mean(yo):+.2f}, positive {sum(x > 0 for x in yo)} of {len(yo)}")
for arm in ARMS:
    best = max(((r["acc"], r["nn"]) for r in R[arm] if r["acc"] is not None), default=None)
    if best:
        print(f"best single model, {arm:15s}: {best[0]:.2f} ({best[1]})")

if (step3c / "forced" / "results.jsonl").exists():
    F = per_net(read(step3c / "forced"))
    O3 = per_net(read(step3c / "originals"))
    print("\n(descriptive, another session) step 3c: forced mean - originals mean, vs Exp 5 knowledge - originals:")
    for nn in A + B:
        if nn in F and nn in O3 and nn in KO_m:
            print(f"  {nn:16s} step 3c {st.mean(F[nn]) - st.mean(O3[nn]):+6.2f}   Exp 5 {KO_m[nn]:+6.2f}   "
                  f"originals mean step 3c {st.mean(O3[nn]):6.2f} / Exp 5 {st.mean(P['originals'][nn]):6.2f}")
