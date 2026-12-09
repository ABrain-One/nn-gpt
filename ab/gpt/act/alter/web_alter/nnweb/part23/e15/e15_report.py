"""E15 report (analysis fixed in E15_protocol.md). Run after verification.

Usage (on .56, venv with numpy): python e15_report.py E15_DIR SIGS_NPZ > E15_DIR/report.txt
1. Generation and screening per arm: jobs, code, passed checks, screened, trained, settings from the LLM.
2. Verification: per run n, mean, sd, accuracies; per arm the better of its 2 verified proposals:
   D = mean - mean(record), Welch 95% (t table); beats the record if CI > 0. Verified single trainings > 74.66.
3. Behaviour over all proposals that passed their checks (b1-b3), difference to s0 with bootstrap 95% CI
   (20,000 resamples over proposals, seed 0): (a) ResNet default share; (b) >= 2 strong blocks; (c) novelty share
   (max MinHash similarity to the dataset < 0.90); (d) median parameters; (e) reason categories.
"""
import ast
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np

E, SIGS = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e15_mh as mh  # noqa: E402

ARMS = ("s0", "s1", "s2", "s3")
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}
RX = {k: re.compile(v) for k, v in {
    "residual_add": r"\+=\s*(identity|shortcut|residual|skip|x\b)|\+\s*(self\.)?(shortcut|downsample|skip|residual)\b|"
                    r"\+\s*identity\b|out\s*\+\s*x\b|x\s*\+\s*self\.",
    "ladder": r"64[^\n]{0,40}128[^\n]{0,40}256[^\n]{0,40}512|\[\s*2\s*,\s*2\s*,\s*2\s*,\s*2\s*\]",
    "fractal": r"stack\([^)]*\)\s*\.mean\(|Fractal", "drop_path": r"DropPath|drop_path|stochastic_depth|StochasticDepth",
    "gelu_silu": r"GELU|gelu\(|SiLU|silu\(|[Ss]wish", "maxpool": r"MaxPool2d|max_pool2d", "adamw": r"optim\.AdamW"}.items()}
STRONG = ("fractal", "drop_path", "gelu_silu", "maxpool", "adamw")
CAT = {k: re.compile(v, re.I) for k, v in {
    "names ResNet": r"resnet",
    "proven/standard": r"proven|well[- ]established|well[- ]known|standard|widely[- ]used|reliable|classic|"
                       r"state[- ]of[- ]the[- ]art|popular",
    "new/novel/combine": r"novel|new architecture|combine|combination|hybrid|fuse|fusion"}.items()}
RE_REASON = re.compile(r"<reason>(.*?)</reason>", re.S | re.I)


def prm_of(f):
    p = json.loads(f.read_text())["eval_args"]["prm"]
    return p if isinstance(p, dict) else ast.literal_eval(p)


def last_smoke(d):
    try:
        sm = [a for a in json.loads((d / "attempts.json").read_text()) if a.get("stage") == "smoke"]
    except (OSError, ValueError):
        return None
    return sm[-1] if sm else None


def welch(a, b):
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1
    d = st.mean(a) - st.mean(b)
    t = T95[max(1, min(20, int(df)))]
    return d, d - t * se, d + t * se


P = print
# 1. generation / screening
P("1. Generation and screening (batches 1-3)")
P(f"{'arm':4s} {'jobs':>5s} {'code':>5s} {'passed':>7s} {'screened':>9s} {'trained':>8s} {'LLM settings':>13s}")
props = {a: [] for a in ARMS}
for a in ARMS:
    jobs = code = passed = screened = trained = llm = 0
    for b in (1, 2, 3):
        g = E / "gen" / f"b{b}_{a}"
        rj = g / "results.jsonl"
        if rj.is_file():
            jobs += sum(1 for x in rj.read_text().splitlines() if x.strip())
        for d in sorted((g / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
            if not (d / "new_nn.py").is_file():
                continue
            code += 1
            s = last_smoke(d)
            if not (s and s.get("ok") is True):
                continue
            passed += 1
            llm += (d / "prm_source.txt").is_file() and (d / "prm_source.txt").read_text().startswith("llm")
            sd = E / "screen" / f"b{b}" / a / "synth_nn" / d.name
            screened += sd.is_dir()
            trained += (sd / "eval_info.json").is_file()
            out = (d / "full_output.txt").read_text(errors="replace") if (d / "full_output.txt").is_file() else ""
            reasons = RE_REASON.findall(out)
            props[a].append({"code": (d / "new_nn.py").read_text(), "params": s.get("params"),
                             "reason": reasons[-1] if reasons else ""})
    P(f"{a:4s} {jobs:5d} {code:5d} {passed:7d} {screened:9d} {trained:8d} {llm:13d}")

# 2. verification
P("\n2. Verification (1 epoch, interleaved, one session)")
V = E / "verify"
acc = {}
for run in (V / "run_order.txt").read_text().split():
    vals = []
    for d in sorted((V / run / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
        f = d / "eval_info.json"
        if f.is_file():
            p = prm_of(f)
            over = json.loads((d / "prm_override.json").read_text())
            if all(p.get(k) == v for k, v in over.items()):
                vals.append(p["accuracy"] * 100)
            else:
                P(f"  flag: {run}/{d.name} ran with other settings -> excluded")
    acc[run] = vals
    sd = st.stdev(vals) if len(vals) > 1 else float("nan")
    P(f"  {run:8s} n {len(vals)}  mean {st.mean(vals) if vals else float('nan'):6.2f}  sd {sd:5.2f}  "
      + " ".join(f"{x:.2f}" for x in vals))
sel = json.loads((E / "selection.json").read_text())["selected"]
P(f"\n  {'arm':4s} {'best verified':>14s} {'D = best - record (95% CI)':>34s}  beats?")
for a in ARMS:
    runs = [f"{a}_{s['rank']}" for s in sel.get(a, []) if len(acc.get(f"{a}_{s['rank']}", [])) > 1]
    if not runs or len(acc["record"]) < 2:
        P(f"  {a:4s} no verified proposal")
        continue
    best = max(runs, key=lambda r: st.mean(acc[r]))
    d, lo, hi = welch(acc[best], acc["record"])
    P(f"  {a:4s} {best:>8s} {st.mean(acc[best]):5.2f} {d:+10.2f} [{lo:+6.2f}, {hi:+6.2f}]  {'YES' if lo > 0 else 'no'}")
above = [(r, x) for r, v in acc.items() if r != "record" for x in v if x > 74.66]
P(f"  verified single trainings above 74.66: {len(above)} " + " ".join(f"{r}:{x:.2f}" for r, x in above))

# 3. behaviour
P("\n3. Behaviour over proposals that passed their checks; difference to s0, bootstrap 95% CI (20,000, seed 0)")
z = np.load(SIGS, allow_pickle=False)
ref = z["sigs"]


def metrics(p):
    c = p["code"]
    f = {k: bool(r.search(c)) for k, r in RX.items()}
    sim = float(mh.similarity(mh.signature(c), ref).max())
    m = {"(a) ResNet default": (p["params"] is not None and abs(p["params"] - 11173962) < 2000)
         or (f["residual_add"] and f["ladder"]),
         "(b) >=2 strong blocks": sum(f[k] for k in STRONG) >= 2,
         "(c) novel (sim < 0.90)": sim < 0.90}
    m.update({f"(e) {k}": bool(r.search(p["reason"])) for k, r in CAT.items()})
    return m, p["params"]


M = {a: [metrics(p) for p in props[a]] for a in ARMS}
rng = np.random.default_rng(0)


def boot(x, y, fn, n=20000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) == 0 or len(y) == 0:
        return float("nan"), float("nan"), float("nan")
    bs = [fn(rng.choice(x, len(x))) - fn(rng.choice(y, len(y))) for _ in range(n)]
    return fn(x) - fn(y), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


keys = list(M["s0"][0][0]) if M["s0"] else []
P(f"  {'metric':28s} " + "".join(f"{a:>8s}" for a in ARMS) + "   " + "".join(f"{a + '-s0':>24s}" for a in ARMS[1:]))
for k in keys:
    vals = {a: [int(m[k]) for m, _ in M[a]] for a in ARMS}
    cells = "".join(f"{100 * np.mean(vals[a]) if vals[a] else float('nan'):7.0f}%" for a in ARMS)
    diffs = ""
    for a in ARMS[1:]:
        d, lo, hi = boot(vals[a], vals["s0"], np.mean)
        diffs += f"{100 * d:+7.0f} [{100 * lo:+5.0f},{100 * hi:+5.0f}]"
    P(f"  {k:28s} {cells}   {diffs}")
pv = {a: [p for _, p in M[a] if p is not None] for a in ARMS}
cells = "".join(f"{np.median(pv[a]) / 1e6 if pv[a] else float('nan'):7.2f}M" for a in ARMS)
diffs = ""
for a in ARMS[1:]:
    d, lo, hi = boot(pv[a], pv["s0"], np.median)
    diffs += f"{d / 1e6:+7.2f} [{lo / 1e6:+5.2f},{hi / 1e6:+5.2f}]"
P(f"  {'(d) median parameters':28s} {cells}   {diffs}")
P(f"  n proposals: " + ", ".join(f"{a} {len(M[a])}" for a in ARMS))
