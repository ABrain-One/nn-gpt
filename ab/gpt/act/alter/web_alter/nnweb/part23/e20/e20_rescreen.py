"""E20 repeated screening setup (no training). = e19_rescreen.py (e0bceb0a) per arm: after the 4 rounds of a
generation, the 5 best proposals OF EACH ARM by their single screen accuracy (ties: earlier round, lower B; only
trainings that used their settings) and the base are trained 3 more times each in one new session, interleaved.

Usage (on .56): python3 e20_rescreen.py GEN_DIR BAR_DIR
Writes GEN_DIR/rescreen (runs base, k0_c1..k0_c5, k1_c1..k1_c5; 3 copies each; run_order.txt) and
GEN_DIR/rescreen_pool.json.
"""
import ast
import json
import shutil
import sys
from pathlib import Path

E, BAR = (Path(a).expanduser() for a in sys.argv[1:3])
OUT = E / "rescreen"
if OUT.exists():
    sys.exit(f"{OUT} exists")
KEEP = ("new_nn.py", "dataframe.df", "prm_override.json", "prm_source.txt")


def prm_of(f):
    p = json.loads(f.read_text())["eval_args"]["prm"]
    return p if isinstance(p, dict) else ast.literal_eval(p)


def make_run(name, src):
    rows = []
    for k in range(3):
        d = OUT / name / "synth_nn" / f"B{k}"
        d.mkdir(parents=True)
        for f in KEEP:
            if (Path(src) / f).is_file():
                shutil.copy2(Path(src) / f, d / f)
        rows.append({"nn": name, "B": k, "code": True, "source": str(src)})
    (OUT / name / "results.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    (OUT / name / "run_meta.json").write_text(json.dumps({"jobs": 3, "run": name, "source": str(src)}, indent=1))


pools, eligible = {}, {}
for arm in ("k0", "k1"):
    cand = []
    for r in (1, 2, 3, 4):
        for d in sorted((E / "screen" / f"r{r}" / arm / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
            f = d / "eval_info.json"
            if not f.is_file():
                continue
            prm, over = prm_of(f), json.loads((d / "prm_override.json").read_text())
            if all(prm.get(k) == v for k, v in over.items()):
                cand.append((-prm["accuracy"], r, int(d.name[1:]), str(d)))
    cand.sort(key=lambda c: c[:3])
    eligible[arm] = len(cand)
    pools[arm] = [{"name": f"{arm}_c{i + 1}", "arm": arm, "round": c[1], "B": c[2],
                   "screen_acc": round(-c[0] * 100, 2), "folder": c[3]} for i, c in enumerate(cand[:5])]
OUT.mkdir(parents=True)
make_run("base", BAR)
order = ["base"]
# interleave the arms in the run order (k0_c1, k1_c1, k0_c2, ...) so neither arm trains later in the session
for i in range(5):
    for arm in ("k0", "k1"):
        if i < len(pools[arm]):
            p = pools[arm][i]
            make_run(p["name"], p["folder"])
            order.append(p["name"])
(OUT / "run_order.txt").write_text("\n".join(order) + "\n")
(E / "rescreen_pool.json").write_text(json.dumps({"eligible": eligible, "pool": pools["k0"] + pools["k1"]}, indent=1))
print(f"E20 rescreen: eligible k0 {eligible['k0']}, k1 {eligible['k1']}; pool {len(order) - 1} + base, 3 runs each "
      f"-> {OUT}")
