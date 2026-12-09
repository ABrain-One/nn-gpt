"""Step 3 (oracle notes): base vs oracle at 2 epochs, decided by the rules recorded on 24 Oct before running.

Part A (same network: RegNet, DenseNet, SqueezeNet, SwinTransformer, DPN107): confirmed if the mean of the per-network
differences (oracle - base, pairs where both trained) is >= +2.0 points and >= 4 of 5 networks are positive.
Part B (transfer: ResNet, AlexNet, VGG, ShuffleNet, MobileNetV2, DPN68, DPN131, BagNet): mean over networks with a
bootstrap 95% CI; the knowledge transfers if the lower bound is > 0.
Also: share trained per arm, share of oracle plans that used the note, and every pair with the oracle plan.
Usage (venv active): python ~/thesis_evidence/oracle_report.py [~/oracle/e2]
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd

A = ["RegNet", "DenseNet", "SqueezeNet", "SwinTransformer", "DPN107"]
B = ["ResNet", "AlexNet", "VGG", "ShuffleNet", "MobileNetV2", "DPN68", "DPN131", "BagNet"]


def rows(run, arm):
    out = []
    for line in (run / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        d = run / "synth_nn" / f"B{r['B']}"
        acc = None
        if r.get("code") and (d / "eval_info.json").exists():
            acc = json.loads((d / "eval_info.json").read_text())["eval_results"]["accuracy"] * 100
        s1 = run / "stage1" / f"B{r['B']}.json"
        plan = (json.loads(s1.read_text()).get("plan") if s1.exists() else None) or {}
        out.append(dict(nn=r["nn"].split("-")[0], sample=int(r["sample"]), arm=arm, acc=acc, code=bool(r.get("code")),
                        used=bool(r.get("used_suggestion")), plan=str(plan.get("change") or "-").replace("\n", " ")))
    return out


def boot(d, n=20000, seed=0):
    rng, d = random.Random(seed), list(d)
    m = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return m[int(.025 * n)], m[int(.975 * n)]


root = Path(sys.argv[1] if len(sys.argv) > 1 else "~/oracle/e2").expanduser()
df = pd.DataFrame(rows(root / "base", "base") + rows(root / "oracle", "oracle"))
print(f"folder {root} | jobs base {sum(df.arm == 'base')}, oracle {sum(df.arm == 'oracle')}")
for arm, g in df.groupby("arm"):
    print(f"  {arm:7s} trained {g.acc.notna().sum()}/{len(g)} | plans that used the note {g.used.sum()}/{len(g)}")
m = df[df.arm == "base"].merge(df[df.arm == "oracle"], on=["nn", "sample"], suffixes=("_b", "_o"))
m["d"] = m.acc_o - m.acc_b

print("\n== every pair (accuracy %, oracle - base points, oracle plan)")
for part, nets in (("A", A), ("B", B)):
    for nn in nets:
        for _, r in m[m.nn == nn].sort_values("sample").iterrows():
            d = f"{r.d:+6.2f}" if pd.notna(r.d) else "     -"
            ab = f"{r.acc_b:6.2f}" if pd.notna(r.acc_b) else "  fail"
            ao = f"{r.acc_o:6.2f}" if pd.notna(r.acc_o) else "  fail"
            print(f" {part} {nn[:15]:15s} s{r['sample']} base {ab} oracle {ao} diff {d} used {str(r.used_o)[0]} | {r.plan_o[:95]}")

per = m.dropna(subset=["d"]).groupby("nn").agg(pairs=("d", "size"), diff=("d", "mean"), base=("acc_b", "mean"),
                                                oracle=("acc_o", "mean"))
used = m.groupby("nn").used_o.mean().mul(100).round(0)
per["used_%"] = used
pd.set_option("display.width", 200)
for part, nets in (("A, same network", A), ("B, transfer", B)):
    t = per.reindex(nets).dropna(subset=["diff"])
    print(f"\n== Part {part}: per network (points)")
    print(t.round(2).to_string())
    d = t["diff"]
    if len(d):
        lo, hi = boot(d)
        print(f"   mean {d.mean():+.2f}, median {d.median():+.2f}, positive {int((d > 0).sum())} of {len(d)}, "
              f"bootstrap 95% CI {lo:+.2f} .. {hi:+.2f}")
    if part.startswith("A"):
        ok = len(d) == 5 and d.mean() >= 2.0 and (d > 0).sum() >= 4
        print(f"   rule A (mean >= +2.0 and >= 4 of 5 positive): {'CONFIRMED' if ok else 'NOT confirmed'}")
    else:
        print(f"   rule B (CI lower bound > 0): {'TRANSFERS' if len(d) and lo > 0 else 'does NOT transfer'}")
