"""Exp 3: base plan vs web plan for the same network and sample (exploratory, heuristic tags).
SIMPLIFY : the plan makes the network smaller (fewer blocks/layers/parameters) - regex on the plan text
IMPLICIT : web plan says used_suggestion = none but names a layer term that is also in the web suggestion
Also: per-network mean vs median of (web - base), because a few outlier pairs can drive a network mean.
Usage: python plans_compare.py [NN,NN,...]   (networks to show side by side)
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

R = Path.home() / "web_alter_runs_exp3"
EXTRA = Path.home() / "web_alter_runs/extra_info_v1/extra_info.json"
SIMPLE = re.compile(r"simpl(if|er)|fewer|smaller|remov|halv|by half|single (conv|layer)|from \d+ to \d+|"
                    r"reduce (the )?(number of|model|parameters|complexity)|decrease the (number|model)", re.I)
TERMS = ["maxpool", "avgpool", "dropout", "layernorm", "batchnorm", "swish", "silu", "depthwise", "separable",
         "convnext", "swin", "attention", "cbam", "squeeze", "excitation", "droppath", "drop path", "lrn",
         "local response", "gelu", "mish", "hardswish", "dilat", "group conv", "shuffle"]


def plans(arm):
    jobs = {json.loads(l)["B"]: json.loads(l) for l in open(R / arm / "results.jsonl") if l.strip()}
    out = []
    for f in (R / arm / "stage1").glob("B*.json"):
        d = json.loads(f.read_text())
        p = d.get("plan") or {}
        out.append(dict(nn=d["nn"], sample=jobs.get(int(f.stem[1:]), {}).get("sample"),
                        change=str(p.get("change", "")),
                        used=str(p.get("used_suggestion", "none")).strip().lower() not in ("none", "", "null", "no")))
    return pd.DataFrame(out)


extra = json.loads(EXTRA.read_text()) if EXTRA.exists() else {}
pb, pw = plans("staged_base"), plans("staged_web")
b = pd.read_csv(R / "staged_base/eval_results.csv").merge(pb, on=["nn", "sample"], how="left")
w = pd.read_csv(R / "staged_web/eval_results.csv").merge(pw, on=["nn", "sample"], how="left")
m = b.merge(w, on=["nn", "sample"], suffixes=("_b", "_w"))
m["change_b"], m["change_w"] = m.change_b.fillna(""), m.change_w.fillna("")
m["simp_b"] = m.change_b.map(lambda t: bool(SIMPLE.search(t)))
m["simp_w"] = m.change_w.map(lambda t: bool(SIMPLE.search(t)))


def implicit(r):
    sug = str(extra.get(r.nn, extra.get(r.nn.split("-")[0], ""))).lower()
    hits = [t for t in TERMS if t in sug and t in r.change_w.lower()]
    return ",".join(hits) if (hits and r.used_w != True) else ""


m["implicit"] = m.apply(implicit, axis=1)
m["d"] = (m.acc_w - m.acc_b) * 100
ok = m[(m.status_b == "ok") & (m.status_w == "ok")]

print(f"plans: base {len(pb)}, web {len(pw)} | pairs {len(m)}, both trained {len(ok)}")
print(f"SIMPLIFY share: base {m.simp_b.mean():.2f}, web {m.simp_w.mean():.2f}")
for (sb, sw), g in ok.groupby(["simp_b", "simp_w"]):
    print(f"  base {'simplify' if sb else 'other   '} / web {'simplify' if sw else 'other   '}: "
          f"{len(g):3d} pairs, {g.nn.nunique():2d} networks, mean diff {g.d.mean():+6.2f}, median {g.d.median():+6.2f}")
imp = m[m.implicit != ""]
print(f"IMPLICIT use (labelled none, but names a suggested layer): {len(imp)} plans in {imp.nn.nunique()} networks; "
      f"pairs both trained {len(ok[ok.implicit != ''])}, mean diff {ok[ok.implicit != ''].d.mean():+.2f}")

per = ok.groupby("nn").d.agg(pairs="count", mean="mean", median="median")
per["simp_b"] = m.groupby("nn").simp_b.sum()
per["simp_w"] = m.groupby("nn").simp_w.sum()
per["implicit"] = m.groupby("nn").implicit.apply(lambda s: (s != "").sum())
per.index = [i.split("-")[0] for i in per.index]
print("\nper network (pairs both trained): mean vs median diff, plans tagged simplify (of 10), implicit web use")
print(per.sort_values("mean").round(2).to_string())
flip = ((per["mean"] > 0) != (per["median"] > 0)).sum()
print(f"mean of network means {per['mean'].mean():+.2f} | mean of network medians {per['median'].mean():+.2f} | "
      f"networks where mean and median have different sign: {flip}")

for nn in (sys.argv[1].split(",") if len(sys.argv) > 1 else []):
    full = next((k for k in m.nn.unique() if k.startswith(nn)), nn)
    print(f"\n######## {full}\nWEB SUGGESTION: {str(extra.get(full, '?'))[:300]}")
    for _, r in m[m.nn == full].sort_values("sample").iterrows():
        a_b = f"{r.acc_b:.3f}" if r.status_b == "ok" else r.status_b
        a_w = f"{r.acc_w:.3f}" if r.status_w == "ok" else r.status_w
        print(f"  s{r['sample']}  base {a_b} {'[S]' if r.simp_b else '   '} | web {a_w} {'[S]' if r.simp_w else '   '}"
              f"{' [implicit: ' + r.implicit + ']' if r.implicit else ''}{' [USED]' if r.used_w == True else ''}")
        print(f"     B: {r.change_b[:140]}\n     W: {r.change_w[:140]}")
