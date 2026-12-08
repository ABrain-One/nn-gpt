"""E19 selection and verification setup (no training), after the repeated screening.

Usage (on .56): python3 e19_select.py GEN_DIR BAR_DIR
Candidates: the 2 pool members with the highest mean of their 3 fresh rescreen runs (only trainings that used their
settings; at least 2 such runs; ties: higher single screen accuracy). Builds GEN_DIR/verify with runs record (= the
base), cand_1, cand_2 (10 copies each, interleaved) and writes GEN_DIR/selection.json (as e18_select.py).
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


rank = []
for p in pool:
    v = runs_of(p["name"])
    p["rescreen"] = [round(x, 2) for x in v]
    if len(v) >= 2:
        rank.append((-st.mean(v), -p["screen_acc"], p))
rank.sort(key=lambda r: r[:2])
base = runs_of("base")
sel = {"cand_1": None, "cand_2": None}
for i, (_, _, p) in enumerate(rank[:2]):
    sel[f"cand_{i + 1}"] = {"round": p["round"], "B": p["B"], "screen_acc": p["screen_acc"],
                            "rescreen_mean": round(st.mean(p["rescreen"]), 2), "folder": p["folder"]}
(E / "selection.json").write_text(json.dumps({"selected": sel, "pool": pool, "base_rescreen": [round(x, 2) for x in base]},
                                             indent=1))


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


order = ["record"]
make_run("record", BAR)
for name, s in sel.items():
    if s:
        make_run(name, s["folder"])
        order.append(name)
(OUT / "run_order.txt").write_text("\n".join(order) + "\n")
print(f"E19 selected {sum(s is not None for s in sel.values())} of {len(pool)} (rescreen); verify runs {len(order)} x 10 -> {OUT}")
