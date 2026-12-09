"""E13 main report (rules fixed 11 Nov, before any E13 main job). Over ALL networks of SET_CSV (the 27 of E9-E12):
G_arm(n) = mean(verify arm) - mean(verify originals) where the arm has a candidate, else 0; arms force (forced web
architectures), own (free replacement), small (E10 prompt), r18 (forced CIFAR ResNet-18). Bootstrap 95% CI over
networks (20,000 resamples, random.Random(0), networks sorted by name), as E9-E12.
  Rule 1: mean of G_force; CI lower bound > 0.
  Rule 2: mean of G_force - G_own; CI lower bound > 0 (the web adds to the LLM's own knowledge).
  Rule 3: mean of G_force - G_r18; CI lower bound > 0 (better than the obvious swap).
  Rule 4: Rule 1 with G_force = 0 where the force candidate has more than 1.5 times the parameters of its original
          or its parameters cannot be counted; CI lower bound > 0.
  Rule 5: mean of G_own - G_small; CI lower bound > 0 (replacement framing beats small edits).
Not rules: G of every arm; parameters and structural class (kept share of the original's architecture lines) of every
candidate; force candidates that stay local edits; the forced architecture each force candidate came from;
best-of-5; winner's curse; spread of the verify originals.
Usage (venv active): python e13_report.py SET_CSV CANDIDATES_JSON VERIFY_DIR [VERIFY_DIR ...]"""
import ast
import difflib
import json
import random
import statistics as st
import sys
from pathlib import Path

import pandas as pd

set_csv, cj = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
verifies = [Path(x).expanduser() for x in sys.argv[3:]]
NETS = sorted(pd.read_csv(set_csv)["nn"])
C = json.loads(cj.read_text())
ARMS = ("force", "own", "small", "r18")
PROT = {"supported_hyperparameters", "train_setup", "learn"}


def read(name):
    out = {}
    for v in verifies:
        run = v / name
        if not (run / "results.jsonl").exists():
            continue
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
            f"{sum(v > 0 for v in vals)}, zero {sum(v == 0 for v in vals)}, negative {sum(v < 0 for v in vals)}, "
            f"bootstrap 95% CI {lo:+.2f} .. {hi:+.2f}")


def params(path, df):
    try:
        import importlib.util
        import torch
        spec = importlib.util.spec_from_file_location(f"p{abs(hash(str(path)))}", path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        prm = dict(pd.read_pickle(df).get("prm") or {})
        for k, v in (("lr", 0.01), ("momentum", 0.9), ("dropout", 0.0)):
            prm.setdefault(k, v)
        net = m.Net((1, 3, 32, 32), (10,), prm, torch.device("cpu"))
        return sum(p.numel() for p in net.parameters())
    except Exception:  # noqa: BLE001
        return None


def arch_lines(src):
    lines, drop = src.splitlines(), set()
    try:
        for node in ast.walk(ast.parse(src)):
            if (isinstance(node, ast.FunctionDef) and node.name in PROT) or isinstance(node, (ast.Import, ast.ImportFrom)):
                drop.update(range(node.lineno - 1, node.end_lineno))
    except SyntaxError:
        pass
    return [l.strip() for i, l in enumerate(lines) if i not in drop and l.strip() and not l.strip().startswith("#")]


def kept(orig, new):
    a, b = arch_lines(orig), arch_lines(new)
    return sum(x.size for x in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()) / max(1, len(a))


V = {arm: read(f"verify_{arm}") for arm in ARMS}
VO = read("originals")  # retrain_exp.py puts the --originals run at OUT/originals
short = lambda n: n.split("-")[0] if n.count("-") >= 4 else n  # noqa: E731
G = {a: {} for a in ARMS}
Bst = {a: {} for a in ARMS}
info = {a: {} for a in ARMS}
curse = {a: [] for a in ARMS}
for n in NETS:
    o = ok(VO.get(n))
    for arm in ARMS:
        c = C.get(n, {}).get(arm, {})
        x = ok(V[arm].get(n))
        if not c.get("candidate") or not x or not o:
            G[arm][n] = Bst[arm][n] = 0.0
            continue
        G[arm][n], Bst[arm][n] = st.mean(x) - st.mean(o), max(x) - max(o)
        curse[arm].append((c["accuracy"] - C[n]["originals_mean"], G[arm][n]))
        d = V[arm][n][0][1]
        org = next(iter(sorted(d.glob("original_*.py"))))
        po, pc = params(org, d / "dataframe.df"), params(d / "new_nn.py", d / "dataframe.df")
        k = kept(org.read_text(), (d / "new_nn.py").read_text())
        info[arm][n] = dict(cand=c["candidate"], po=po, pc=pc, kept=k,
                            cls="replacement" if k < 0.25 else "rewrite" if k < 0.75 else "local")

print(f"E13 report: {len(NETS)} networks; verify folders {', '.join(map(str, verifies))}")
for arm in ARMS:
    print(f"  {arm}: candidates for {sum(bool(C.get(n, {}).get(arm, {}).get('candidate')) for n in NETS)} networks")
print(f"\n{'network':16s}" + "".join(f"{'G_' + a:>9s}" for a in ARMS) + "   force candidate (class, params x)")
for n in NETS:
    f = info["force"].get(n)
    fx = (f"{f['cand']} {f['cls']} x{f['pc'] / f['po']:.2f}" if f and f["po"] and f["pc"] else
          (f"{f['cand']} {f['cls']} not counted" if f else "-"))
    print(f"{short(n)[:16]:16s}" + "".join(f"{G[a][n]:+9.2f}" for a in ARMS) + f"   {fx}")

gf = [G["force"][n] for n in NETS]
r2 = [G["force"][n] - G["own"][n] for n in NETS]
r3 = [G["force"][n] - G["r18"][n] for n in NETS]
r4 = [0.0 if (n in info["force"] and (not info["force"][n]["po"] or not info["force"][n]["pc"]
              or info["force"][n]["pc"] > 1.5 * info["force"][n]["po"])) else G["force"][n] for n in NETS]
r5 = [G["own"][n] - G["small"][n] for n in NETS]
print()
for label, vals in (("Rule 1, G_force, all networks", gf), ("Rule 2, G_force - G_own, all networks", r2),
                    ("Rule 3, G_force - G_r18, all networks", r3),
                    ("Rule 4, G_force without candidates above 1.5x parameters", r4),
                    ("Rule 5, G_own - G_small, all networks", r5)):
    print(line(label, vals))
    lo, _ = boot(vals)
    print(f"   -> {label.split(',')[0]}: {'PASSES' if lo > 0 else 'FAILS'} (CI lower bound {lo:+.2f})")
print()
for arm in ARMS:
    print("(not a rule) " + line(f"G_{arm}, all networks", [G[arm][n] for n in NETS]))
    print("(not a rule) " + line(f"best-of-5, {arm} - originals", [Bst[arm][n] for n in NETS]))
    cn = [n for n in NETS if info[arm].get(n)]
    if cn:
        print("(not a rule) " + line(f"G_{arm}, candidate networks only", [G[arm][n] for n in cn]))
        cls = [info[arm][n]["cls"] for n in cn]
        print(f"(not a rule) {arm} candidates by class: " + ", ".join(f"{c} {cls.count(c)}" for c in
                                                                         ("replacement", "rewrite", "local")))
        rat = [info[arm][n]["pc"] / info[arm][n]["po"] for n in cn if info[arm][n]["po"] and info[arm][n]["pc"]]
        if rat:
            print(f"(not a rule) {arm} candidates: params ratio median x{st.median(rat):.2f}, above 1.5x {sum(r > 1.5 for r in rat)}, "
                  f"smaller than the original {sum(r < 1 for r in rat)} (of {len(rat)} counted)")
    if curse[arm]:
        adv, ver = zip(*curse[arm])
        print(f"(not a rule) winner's curse {arm}: screen advantage {st.mean(adv):+.2f}, verify {st.mean(ver):+.2f}")
sd = [st.stdev(ok(VO[n])) for n in NETS if len(ok(VO.get(n))) > 1]
if sd:
    print(f"(not a rule) verify originals: {len(sd)} networks, median standard deviation {st.median(sd):.2f} points")
fr = {}
for n, f in info["force"].items():
    fr.setdefault(f["cand"].split()[0], []).append(short(n))
print("(not a rule) force candidates by forced architecture: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in sorted(fr.items())))
