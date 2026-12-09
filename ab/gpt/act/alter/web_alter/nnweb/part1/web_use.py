"""Exp 3: did stage 1 use the web suggestion, and how did the paired accuracy difference look when it did?
Exploratory (the 'used' split depends on the model's own choice, so it is not a randomised comparison).
Usage: python web_use.py [NN,NN,...]   (networks to show in detail)
"""
import json
import sys
from pathlib import Path

import pandas as pd

R = Path.home() / "web_alter_runs_exp3"
EXTRA = Path.home() / "web_alter_runs/extra_info_v1/extra_info.json"

jobs = {json.loads(l)["B"]: json.loads(l) for l in open(R / "staged_web/results.jsonl") if l.strip()}
rows = []
for f in (R / "staged_web/stage1").glob("B*.json"):
    b = int(f.stem[1:])
    d = json.loads(f.read_text())
    plan = d.get("plan") or {}
    used = str(plan.get("used_suggestion", "none")).strip()
    rows.append(dict(nn=d["nn"], sample=jobs.get(b, {}).get("sample"), B=b,
                     used=used.lower() not in ("none", "", "null", "no"), used_text=used[:90],
                     change=str(plan.get("change", ""))[:150]))
plans = pd.DataFrame(rows)
b = pd.read_csv(R / "staged_base/eval_results.csv")
w = pd.read_csv(R / "staged_web/eval_results.csv")
m = b.merge(w, on=["nn", "sample"], suffixes=("_b", "_w")).merge(plans, on=["nn", "sample"], how="left")
m["d"] = (m.acc_w - m.acc_b) * 100
both = m[(m.status_b == "ok") & (m.status_w == "ok")]
print(f"web plans: {len(plans)} | used a suggestion: {plans.used.sum()}")
for flag, g in both.groupby("used"):
    print(f"  {'USED' if flag else 'NOT USED'}: {len(g)} pairs both trained, {g.nn.nunique()} networks, "
          f"mean diff {g.d.mean():+.2f} points, median {g.d.median():+.2f}")
print(f"  success when used: web {m[m.used == True].status_w.eq('ok').mean():.2f} vs base {m[m.used == True].status_b.eq('ok').mean():.2f} | "
      f"not used: web {m[m.used == False].status_w.eq('ok').mean():.2f} vs base {m[m.used == False].status_b.eq('ok').mean():.2f}")
print("\nper network: plans that used the suggestion / 10, mean diff of pairs both trained")
t = m.groupby("nn").agg(used=("used", "sum"), pairs=("d", "count"), diff=("d", "mean")).sort_values("diff")
print(t.round(2).to_string())
extra = json.loads(EXTRA.read_text()) if EXTRA.exists() else {}
for nn in (sys.argv[1].split(",") if len(sys.argv) > 1 else []):
    full = next((k for k in m.nn.unique() if k.startswith(nn)), nn)
    print(f"\n######## {full}\nWEB SUGGESTION: {str(extra.get(full, extra.get(nn, '?')))[:400]}")
    for _, r in m[m.nn == full].sort_values("sample").iterrows():
        acc = f"base {r.acc_b if r.status_b == 'ok' else r.status_b} | web {r.acc_w if r.status_w == 'ok' else r.status_w}"
        print(f"  s{r['sample']} {'USED' if r.used else 'none'} | {acc} | {r.used_text if r.used else ''}\n     plan: {r.change}")
