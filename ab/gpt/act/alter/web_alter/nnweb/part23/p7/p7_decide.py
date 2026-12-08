"""P7 decision per band (rule fixed in P7_protocol.md): each band's verified best against the record of the same session,
Welch 95% (as e18_decide.py 70f6bd26); accepted if the lower bound > 0. Usage: python3 p7_decide.py VERIFY_DIR
Writes VERIFY_DIR/decision.json; prints only the accepted bands or NONE."""
import ast
import json
import math
import statistics as st
import sys
from pathlib import Path

V = Path(sys.argv[1]).expanduser()
OUT = V / "decision.json"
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
       "sd": {r: st.stdev(v) for r, v in acc.items() if len(v) > 1}, "excluded": excluded, "bands": {}}
for band in [r for r in acc if r != "record"]:
    if len(acc[band]) > 1 and len(acc["record"]) > 1:
        d, lo, hi = welch(acc[band], acc["record"])
        res["bands"][band] = {"D": d, "lo": lo, "hi": hi, "accepted": lo > 0,
                              "file": str(V / band / "synth_nn" / "B0" / "new_nn.py")}
OUT.write_text(json.dumps(res, indent=1))
acc_b = [b for b, x in res["bands"].items() if x["accepted"]]
print(" ".join(acc_b) if acc_b else "NONE")
