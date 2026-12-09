"""Step 3b (forced plan): base vs forced at 2 epochs, decided by the rules recorded on 27 Oct before running.
 
Part A (RegNet, DenseNet, SqueezeNet, SwinTransformer, DPN107): confirmed if the mean of the per-network differences
(forced - base, pairs where both trained) is >= +2.0 points and >= 4 of 5 networks are positive.
Part B (SiLU on ResNet, AlexNet, VGG, ShuffleNet, MobileNetV2, DPN68, DPN131, BagNet): mean over networks with a
bootstrap 95% CI; SiLU transfers if the lower bound is > 0.
Also: share trained per arm, and whether each forced model's code really contains the change (heuristic regex check
against the original LEMUR code (original_*.py, else nn_code in dataframe.df, else the paired base model's code).
Usage (venv active): python ~/thesis_evidence/forced_report.py [~/oracle/e2f] [~/oracle/gen_forced]
"""
import json
import random
import re
import sys
from pathlib import Path
 
import pandas as pd
 
A = ["RegNet", "DenseNet", "SqueezeNet", "SwinTransformer", "DPN107"]
B = ["ResNet", "AlexNet", "VGG", "ShuffleNet", "MobileNetV2", "DPN68", "DPN131", "BagNet"]
RELU = re.compile(r"\bReLU6?\b|\brelu6?_?\b")
SILU = re.compile(r"\bSiLU\b|\bsilu\b")
 
 
def code_of(dirs):
    for d in dirs:
        if not d.exists():
            continue
        for name in ("new_nn.py", "nn.py", "code.py"):
            if (d / name).exists():
                return (d / name).read_text(errors="replace")
        py = sorted(p for p in d.glob("*.py") if not p.name.startswith("original_"))
        if py:
            return py[0].read_text(errors="replace")
    return None
 
 
def original_code(dirs):
    for d in dirs:
        if not d.exists():
            continue
        o = sorted(d.glob("original_*.py"))
        if o:
            return o[0].read_text(errors="replace")
        f = d / "dataframe.df"
        if f.exists():
            try:
                r = pd.read_pickle(f)
                c = r.get("nn_code") if hasattr(r, "get") else None
                if isinstance(c, str) and c.strip():
                    return c
            except Exception:  # noqa: BLE001
                pass
    return None
 
 
def first_conv(c):
    m = re.search(r"Conv2d\(([^)]*)\)", c or "")
    return m.group(1) if m else ""
 
 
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
 
 
def rows(run, gen, arm):
    out = []
    for line in (run / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        dirs = [run / "synth_nn" / f"B{r['B']}"] + ([gen / "synth_nn" / f"B{r['B']}"] if gen else [])
        acc = None
        if r.get("code") and (dirs[0] / "eval_info.json").exists():
            acc = json.loads((dirs[0] / "eval_info.json").read_text())["eval_results"]["accuracy"] * 100
        out.append(dict(nn=r["nn"].split("-")[0], sample=int(r["sample"]), arm=arm, acc=acc, code=bool(r.get("code")),
                        src=code_of(dirs), orig=original_code(dirs)))
    return out
 
 
def boot(d, n=20000, seed=0):
    rng, d = random.Random(seed), list(d)
    m = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return m[int(.025 * n)], m[int(.975 * n)]
 
 
root = Path(sys.argv[1] if len(sys.argv) > 1 else "~/oracle/e2f").expanduser()
gen = Path(sys.argv[2] if len(sys.argv) > 2 else "~/oracle/gen_forced").expanduser()
df = pd.DataFrame(rows(root / "base", None, "base") + rows(root / "forced", gen, "forced"))
print(f"folder {root} | jobs base {sum(df.arm == 'base')}, forced {sum(df.arm == 'forced')}")
for arm, g in df.groupby("arm"):
    print(f"  {arm:7s} trained {g.acc.notna().sum()}/{len(g)} | with code {g.code.sum()}/{len(g)}")
m = df[df.arm == "base"].merge(df[df.arm == "forced"], on=["nn", "sample"], suffixes=("_b", "_f"))
m["d"] = m.acc_f - m.acc_b
m["ref"] = [o if isinstance(o, str) else b for o, b in zip(m.orig_f, m.src_b)]
m["ref_kind"] = ["original" if isinstance(o, str) else "base" for o in m.orig_f]
m["impl"] = [implemented(nn, s, r) for nn, s, r in zip(m.nn, m.src_f, m.ref)]
print(f"implementation check compared against: {m.ref_kind.value_counts().to_dict()} (heuristic regex; '?' = no code)")
 
print("\n== every pair (accuracy %, forced - base points, change in the code)")
for part, nets in (("A", A), ("B", B)):
    for nn in nets:
        for _, r in m[m.nn == nn].sort_values("sample").iterrows():
            d = f"{r.d:+6.2f}" if pd.notna(r.d) else "     -"
            ab = f"{r.acc_b:6.2f}" if pd.notna(r.acc_b) else "  fail"
            af = f"{r.acc_f:6.2f}" if pd.notna(r.acc_f) else "  fail"
            print(f" {part} {nn[:15]:15s} s{r['sample']} base {ab} forced {af} diff {d} implemented {r.impl}")
 
ok = m.dropna(subset=["d"])
per = ok.groupby("nn").agg(pairs=("d", "size"), diff=("d", "mean"), base=("acc_b", "mean"), forced=("acc_f", "mean"))
per["impl_yes"] = m.groupby("nn").impl.apply(lambda s: f"{(s == 'yes').sum()}/{len(s)}")
pd.set_option("display.width", 200)
for part, nets in (("A, same network", A), ("B, SiLU transfer", B)):
    t = per.reindex(nets).dropna(subset=["diff"])
    print(f"\n== Part {part}: per network (points)")
    print(t.round(2).to_string())
    d = t["diff"]
    lo = hi = float("nan")
    if len(d):
        lo, hi = boot(d)
        print(f"   mean {d.mean():+.2f}, median {d.median():+.2f}, positive {int((d > 0).sum())} of {len(d)}, "
              f"bootstrap 95% CI {lo:+.2f} .. {hi:+.2f}")
    if part.startswith("A"):
        okA = len(d) == 5 and d.mean() >= 2.0 and (d > 0).sum() >= 4
        print(f"   rule A (mean >= +2.0 and >= 4 of 5 positive): {'CONFIRMED' if okA else 'NOT confirmed'}")
    else:
        print(f"   rule B (CI lower bound > 0): {'TRANSFERS' if len(d) and lo > 0 else 'does NOT transfer'}")
 
y = ok[ok.impl == "yes"]
if len(y):
    pn = y.groupby("nn").d.mean()
    print(f"\n== secondary (not a decision rule): only pairs where the change is in the code: {len(y)} pairs, "
          f"{len(pn)} networks, mean over networks {pn.mean():+.2f}, positive {int((pn > 0).sum())} of {len(pn)}")
