"""E20 arm report (analysis fixed in E20_protocol.md): does Part I's verified knowledge (arm k1) help the refinement
designer compared with the same prompt without it (arm k0)? Run once, after the E20c report (or, if E20c is not
built, after generation 3).

Usage (on .56): python3 e20_report.py E20_ROOT
Screen data: every proposal that passed its checks and trained with its settings, delta = its screen accuracy minus the
base's screen accuracy in the same round (same session). Welch 95% intervals with a t table (df floored to the next
lower table entry; conservative).
  PRIMARY A: mean delta k1 - mean delta k0, pooled over all generations and rounds ->
             "Part I knowledge raises screen accuracy" if CI > 0, "lowers it" if CI < 0, else "no difference shown".
  Secondary: per generation the same difference; proposals with code / passed the checks / trained per arm; share of
             trained proposals above the base; best single screen accuracy per arm; verified head-to-head per
             generation (best verified k1 candidate - best verified k0 candidate, 10 vs 10); which arm the accepted
             candidate came from; knowledge use: share of passed proposals whose <reason> names each knowledge item and
             share whose code contains each module, per arm (k0 is the control for what the LLM does anyway).
"""
import ast
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).expanduser()
TT = [(1, 12.706), (2, 4.303), (3, 3.182), (4, 2.776), (5, 2.571), (6, 2.447), (7, 2.365), (8, 2.306), (9, 2.262),
      (10, 2.228), (12, 2.179), (15, 2.131), (20, 2.086), (25, 2.060), (30, 2.042), (40, 2.021), (60, 2.000),
      (120, 1.980)]
ARMS = ("k0", "k1")
REASON_KEYS = {"SiLU / Swish": r"\bsilu\b|swish", "Mish": r"\bmish\b", "BatchNorm": r"batch ?norm",
               "stride / resolution layout": r"stride|resolution|downsampl", "ResNet-9 / fast CIFAR nets":
               r"resnet-?9|cifarresidual|from-scratch cnn", "squeeze-excitation / CBAM": r"squeeze|excitation|\bse\b|cbam",
               "stochastic depth / drop-path": r"stochastic depth|drop.?path", "smaller model":
               r"smaller|fewer parameters", "earlier experiments named": r"earlier experiment|verified|knowledge"}
CODE_KEYS = {"SiLU": r"SiLU|silu\(", "Mish": r"Mish|mish\(", "BatchNorm2d": r"BatchNorm2d",
             "squeeze-excitation": r"(AdaptiveAvgPool2d|adaptive_avg_pool2d)[\s\S]{0,400}sigmoid", "CBAM": r"CBAM",
             "drop-path": r"DropPath|drop_path|stochastic", "Dropout2d": r"Dropout2d"}


def tq(df):
    t = TT[0][1]
    for k, v in TT:
        if df >= k:
            t = v
    return t if df < 120 else 1.980


def welch(a, b):
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan"), float("nan")
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1
    d = st.mean(a) - st.mean(b)
    t = tq(df)
    return d, d - t * se, d + t * se


def acc_ok(d):
    f = d / "eval_info.json"
    if not f.is_file():
        return None
    p = json.loads(f.read_text())["eval_args"]["prm"]
    p = p if isinstance(p, dict) else ast.literal_eval(p)
    over = json.loads((d / "prm_override.json").read_text())
    return p["accuracy"] * 100 if all(p.get(k) == v for k, v in over.items()) else None


def last_smoke(d):
    try:
        sm = [a for a in json.loads((d / "attempts.json").read_text()) if a.get("stage") == "smoke"]
    except (OSError, ValueError):
        return None
    return sm[-1] if sm else None


def reason(d):
    f = d / "full_output.txt"
    if not f.is_file():
        return ""
    r = re.findall(r"<reason>(.*?)</reason>", f.read_text(errors="replace"), re.S | re.I)
    return r[-1].lower() if r else ""


deltas = {a: [] for a in ARMS}
per_gen = {}
counts = {a: {"code": 0, "passed": 0, "trained": 0, "above": 0} for a in ARMS}
best = {a: (float("-inf"), "") for a in ARMS}
use_r = {a: {k: 0 for k in REASON_KEYS} for a in ARMS}
use_c = {a: {k: 0 for k in CODE_KEYS} for a in ARMS}
gens = sorted((p for p in ROOT.glob("g*") if p.is_dir()), key=lambda p: int(p.name[1:]))
for E in gens:
    g = E.name
    per_gen[g] = {a: [] for a in ARMS}
    for r in (1, 2, 3, 4):
        S = E / "screen" / f"r{r}"
        b = acc_ok(S / "record" / "synth_nn" / "B0") if S.is_dir() else None
        for a in ARMS:
            for d in sorted((E / "gen" / f"r{r}_{a}" / "synth_nn").glob("B*")):
                if not (d / "new_nn.py").is_file():
                    continue
                counts[a]["code"] += 1
                s = last_smoke(d)
                if not (s and s.get("ok") is True):
                    continue
                counts[a]["passed"] += 1
                src, rs = (d / "new_nn.py").read_text(errors="replace"), reason(d)
                for k, pat in REASON_KEYS.items():
                    use_r[a][k] += bool(re.search(pat, rs))
                for k, pat in CODE_KEYS.items():
                    use_c[a][k] += bool(re.search(pat, src))
            if b is None:
                continue
            for d in sorted((S / a / "synth_nn").glob("B*")):
                x = acc_ok(d)
                if x is None:
                    continue
                counts[a]["trained"] += 1
                counts[a]["above"] += x > b
                deltas[a].append(x - b)
                per_gen[g][a].append(x - b)
                if x > best[a][0]:
                    best[a] = (x, f"{g} r{r} {d.name}")

print("E20 arm report (k1 = with Part I knowledge, k0 = without)\n")
d, lo, hi = welch(deltas["k1"], deltas["k0"])
verdict = ("Part I knowledge raises screen accuracy" if lo > 0 else "Part I knowledge lowers screen accuracy" if hi < 0
           else "no difference shown")
print(f"PRIMARY A: mean screen delta k1 - k0 = {d:+.2f} [{lo:+.2f}, {hi:+.2f}] (n k1 {len(deltas['k1'])}, "
      f"k0 {len(deltas['k0'])}) -> {verdict}")
for a in ARMS:
    v = deltas[a]
    print(f"  {a}: mean delta {st.mean(v) if v else float('nan'):+.2f}, median "
          f"{st.median(v) if v else float('nan'):+.2f}")
print("\nPer generation (mean delta k1 - k0):")
for g, v in per_gen.items():
    d, lo, hi = welch(v["k1"], v["k0"])
    print(f"  {g}: {d:+.2f} [{lo:+.2f}, {hi:+.2f}] (n k1 {len(v['k1'])}, k0 {len(v['k0'])})")
print("\nProposals per arm (with code / passed checks / trained / above the base in the same round):")
for a in ARMS:
    c = counts[a]
    print(f"  {a}: {c['code']} / {c['passed']} / {c['trained']} / {c['above']} "
          f"({100 * c['above'] / max(1, c['trained']):.0f}% of trained); best single screen {best[a][0]:.2f} ({best[a][1]})")
print("\nVerified head-to-head per generation (best verified k1 candidate - best verified k0 candidate, Welch 95%):")
for E in gens:
    V = E / "verify"
    if not (V / "run_order.txt").is_file():
        print(f"  {E.name}: no verification")
        continue
    runs = {}
    for run in (V / "run_order.txt").read_text().split():
        runs[run] = [x for x in (acc_ok(d) for d in (V / run / "synth_nn").glob("B*")) if x is not None]
    bk = {a: max((r for r in runs if r.startswith(a) and len(runs[r]) > 1), key=lambda r: st.mean(runs[r]),
                 default=None) for a in ARMS}
    dec = json.loads((E / "decision.json").read_text()) if (E / "decision.json").is_file() else {}
    line = ", ".join(f"{r} {st.mean(v):.2f} (n {len(v)})" for r, v in runs.items() if v)
    if bk["k0"] and bk["k1"]:
        d, lo, hi = welch(runs[bk["k1"]], runs[bk["k0"]])
        line += f" | {bk['k1']} - {bk['k0']} {d:+.2f} [{lo:+.2f}, {hi:+.2f}]"
    line += f" | {'ACCEPTED ' + dec.get('best', '') if dec.get('accepted') else 'not accepted'}"
    print(f"  {E.name}: {line}")
print("\nKnowledge use, share of passed proposals (reason names it | code contains it):")
for k in REASON_KEYS:
    print(f"  reason {k:30s} " + "  ".join(f"{a} {100 * use_r[a][k] / max(1, counts[a]['passed']):3.0f}%" for a in ARMS))
for k in CODE_KEYS:
    print(f"  code   {k:30s} " + "  ".join(f"{a} {100 * use_c[a][k] / max(1, counts[a]['passed']):3.0f}%" for a in ARMS))
