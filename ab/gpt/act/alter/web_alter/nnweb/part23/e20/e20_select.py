"""E20 selection and verification setup (no training), after the repeated screening. = e19_select.py (8be738e7) per
arm: the 2 pool members OF EACH ARM with the highest mean of their 3 fresh rescreen runs (only trainings that used
their settings; at least 2 such runs; ties: higher single screen accuracy).

Usage (on .56): python3 e20_select.py GEN_DIR BAR_DIR
Builds GEN_DIR/verify with runs record (= the base), k0_cand_1, k1_cand_1, k0_cand_2, k1_cand_2 (10 copies each,
interleaved) and writes GEN_DIR/selection.json. e18_decide.py (70f6bd26, unchanged) then accepts the candidate with
the highest verified mean if its Welch 95% interval against the base is above 0.
"""
import ast
import json
import shutil
import statistics as st
import sys
from pathlib import Path

E, BAR = (Path(a).expanduser() for a in sys.argv[1:3])
OUT = E / "verify"
if OUT.exists():
    sys.exit(f"{OUT} exists")
KEEP = ("new_nn.py", "dataframe.df", "prm_override.json", "prm_source.txt")
pool = json.loads((E / "rescreen_pool.json").read_text())["pool"]


def runs_of(name):
    vals = []
    for d in (E / "rescreen" / name / "synth_nn").glob("B*"):
        f = d / "eval_info.json"
        if not f.is_file():
            continue
        p = json.loads(f.read_text())["eval_args"]["prm"]
        p = p if isinstance(p, dict) else ast.literal_eval(p)
        over = json.loads((d / "prm_override.json").read_text())
        if all(p.get(k) == v for k, v in over.items()):
            vals.append(p["accuracy"] * 100)
    return vals


sel = {}
for arm in ("k0", "k1"):
    rank = []
    for p in pool:
        if p["arm"] != arm:
            continue
        v = runs_of(p["name"])
        p["rescreen"] = [round(x, 2) for x in v]
        if len(v) >= 2:
            rank.append((-st.mean(v), -p["screen_acc"], p))
    rank.sort(key=lambda r: r[:2])
    for i in (0, 1):
        s = None
        if i < len(rank):
            p = rank[i][2]
            s = {"arm": arm, "pool_name": p["name"], "round": p["round"], "B": p["B"], "screen_acc": p["screen_acc"],
                 "rescreen_mean": round(st.mean(p["rescreen"]), 2), "folder": p["folder"]}
        sel[f"{arm}_cand_{i + 1}"] = s
base = runs_of("base")
(E / "selection.json").write_text(json.dumps({"selected": sel, "pool": pool,
                                             "base_rescreen": [round(x, 2) for x in base]}, indent=1))


def make_run(name, src):
    rows = []
    for k in range(10):
        d = OUT / name / "synth_nn" / f"B{k}"
        d.mkdir(parents=True)
        for f in KEEP:
            if (Path(src) / f).is_file():
                shutil.copy2(Path(src) / f, d / f)
        rows.append({"nn": name, "B": k, "code": True, "source": str(src)})
    (OUT / name / "results.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    (OUT / name / "run_meta.json").write_text(json.dumps({"jobs": 10, "run": name, "source": str(src)}, indent=1))


OUT.mkdir(parents=True)
order = ["record"]
make_run("record", BAR)
for name in ("k0_cand_1", "k1_cand_1", "k0_cand_2", "k1_cand_2"):
    if sel.get(name):
        make_run(name, sel[name]["folder"])
        order.append(name)
(OUT / "run_order.txt").write_text("\n".join(order) + "\n")
print(f"E20 selected {len(order) - 1} (k0 {sum(1 for k, v in sel.items() if v and k.startswith('k0'))}, "
      f"k1 {sum(1 for k, v in sel.items() if v and k.startswith('k1'))}); verify runs {len(order)} x 10 -> {OUT}")
