"""Exp 3 noise floor: pairs where base and web planned (nearly) the same change.
If the plan is the same, the accuracy difference is code-writing + training noise, not knowledge.
Similarity = difflib ratio of the two plan texts (lower-cased); threshold given as argument (default 0.8).
Usage: python same_plan_noise.py [THRESHOLD]
"""
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

R = Path.home() / "web_alter_runs_exp3"
TH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.8


def plans(arm):
    jobs = {json.loads(l)["B"]: json.loads(l) for l in open(R / arm / "results.jsonl") if l.strip()}
    out = []
    for f in (R / arm / "stage1").glob("B*.json"):
        d = json.loads(f.read_text())
        out.append(dict(nn=d["nn"], sample=jobs.get(int(f.stem[1:]), {}).get("sample"),
                        change=str((d.get("plan") or {}).get("change", ""))))
    return pd.DataFrame(out)


b = pd.read_csv(R / "staged_base/eval_results.csv").merge(plans("staged_base"), on=["nn", "sample"], how="left")
w = pd.read_csv(R / "staged_web/eval_results.csv").merge(plans("staged_web"), on=["nn", "sample"], how="left")
m = b.merge(w, on=["nn", "sample"], suffixes=("_b", "_w"))
m = m[(m.status_b == "ok") & (m.status_w == "ok")].copy()
m["sim"] = [SequenceMatcher(None, str(x).lower(), str(y).lower()).ratio() for x, y in zip(m.change_b, m.change_w)]
m["d"] = (m.acc_w - m.acc_b) * 100
same, diff = m[m.sim >= TH], m[m.sim < TH]
for name, g in (("SAME plan", same), ("different plan", diff)):
    print(f"{name:15s} (sim {'>=' if g is same else '<'} {TH}): {len(g):3d} pairs, {g.nn.nunique():2d} networks | "
          f"mean diff {g.d.mean():+6.2f} | SD {g.d.std():5.2f} | mean |diff| {g.d.abs().mean():5.2f} | "
          f"max |diff| {g.d.abs().max():5.2f}")
print(f"\nimplied noise SD of one network mean over 10 pairs (same-plan SD / sqrt(10)): {same.d.std() / 10 ** .5:.2f} points")
print("\nSAME-plan pairs, largest |diff| first:")
for _, r in same.reindex(same.d.abs().sort_values(ascending=False).index).head(15).iterrows():
    print(f"  {r.nn.split('-')[0]:18s} s{r['sample']}  base {r.acc_b:.3f}  web {r.acc_w:.3f}  diff {r.d:+6.2f}  sim {r.sim:.2f}"
          f"\n     {str(r.change_w)[:120]}")
