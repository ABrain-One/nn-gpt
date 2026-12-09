"""P6 acceptance (= e18_decide.py 70f6bd26; the run "base" is not a candidate; also D of the best candidate against
the base). Original: E18 acceptance for one generation (rule fixed in E18_protocol.md; no human reads the numbers before the end).

Usage (on .56): python3 e18_decide.py GEN_DIR
Reads GEN_DIR/verify (runs record = the generation's base, cand_1, cand_2; 10 trainings each; trainings that did not
run with their settings are excluded, as e17_report.py). The candidate with the higher verified mean is accepted as the
next base if its Welch 95% interval of D = mean(cand) - mean(base) is above 0 (t table as e17_report.py). Writes
GEN_DIR/decision.json (numbers) and prints only ACCEPTED or NOT ACCEPTED.
"""
import ast
import json
import math
import statistics as st
import sys
from pathlib import Path

E = Path(sys.argv[1]).expanduser()
V = E / "verify"
OUT = E / "decision.json"
if OUT.exists():
    sys.exit(f"{OUT} exists")
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}


def prm_of(f):
    p = json.loads(f.read_text())["eval_args"]["prm"]
    return p if isinstance(p, dict) else ast.literal_eval(p)


def welch(a, b):
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1
    d = st.mean(a) - st.mean(b)
    t = T95[max(1, min(20, int(df)))]
    return d, d - t * se, d + t * se


acc, excluded = {}, []
for run in (V / "run_order.txt").read_text().split():
    vals = []
    for d in sorted((V / run / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
        f = d / "eval_info.json"
        if f.is_file():
            p, over = prm_of(f), json.loads((d / "prm_override.json").read_text())
            if all(p.get(k) == v for k, v in over.items()):
                vals.append(p["accuracy"] * 100)
            else:
                excluded.append(f"{run}/{d.name}")
    acc[run] = vals
res = {"n": {r: len(v) for r, v in acc.items()}, "mean": {r: st.mean(v) for r, v in acc.items() if v},
       "excluded": excluded, "accepted": False}
cands = [r for r in acc if r not in ("record", "base") and len(acc[r]) > 1]
if len(acc.get("record", [])) > 1 and cands:
    best = max(cands, key=lambda r: st.mean(acc[r]))
    d, lo, hi = welch(acc[best], acc["record"])
    res.update(best=best, D=d, lo=lo, hi=hi, accepted=lo > 0)
    if len(acc.get("base", [])) > 1:
        db, lob, hib = welch(acc[best], acc["base"])
        res.update(D_base=db, lo_base=lob, hi_base=hib)
    if lo > 0:
        res["next_base"] = str(V / best / "synth_nn" / "B0" / "new_nn.py")
        res["next_base_acc"] = round(st.mean(acc[best]) / 100, 4)
OUT.write_text(json.dumps(res, indent=1))
print("ACCEPTED" if res["accepted"] else "NOT ACCEPTED")
