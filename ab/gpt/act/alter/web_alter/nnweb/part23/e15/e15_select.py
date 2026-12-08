"""E15 selection and verification setup (no training), after the 3 screening batches.

Usage (on .56): python3 e15_select.py E15_DIR RECORD_DIR
Reads E15_DIR/screen/b{1,2,3}/{s0..s3}/synth_nn/B*/eval_info.json. A screened proposal counts only if its training
used its settings (lr, batch, momentum, transform equal to its prm_override.json). Per arm the 2 best by screen
accuracy (ties: earlier batch, lower B). Writes E15_DIR/selection.json and builds E15_DIR/verify with the runs
record (5 copies of RECORD_DIR) and <arm>_<rank> (5 copies of the selected proposal), run_order.txt interleaved
(record, s0_1, s0_2, s1_1, ...), for retrain_exp_e14.py.
"""
import ast
import json
import shutil
import sys
from pathlib import Path

E, REC = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
OUT = E / "verify"
if OUT.exists():
    sys.exit(f"{OUT} exists")
KEEP = ("new_nn.py", "dataframe.df", "prm_override.json", "prm_source.txt")
N = 5


def prm_of(f):
    p = json.loads(f.read_text())["eval_args"]["prm"]
    return p if isinstance(p, dict) else ast.literal_eval(p)


sel, notes = {}, []
for arm in ("s0", "s1", "s2", "s3"):
    cand = []
    for b in (1, 2, 3):
        run = E / "screen" / f"b{b}" / arm / "synth_nn"
        for d in sorted(run.glob("B*"), key=lambda p: int(p.name[1:])):
            f = d / "eval_info.json"
            if not f.is_file():
                continue
            prm, over = prm_of(f), json.loads((d / "prm_override.json").read_text())
            diff = {k: prm.get(k) for k in over if prm.get(k) != over[k]}
            if diff:
                notes.append(f"{arm} b{b} {d.name}: ran with {diff} -> not eligible")
                continue
            cand.append((-prm["accuracy"], b, int(d.name[1:]), d))
    cand.sort(key=lambda c: c[:3])
    sel[arm] = [{"rank": i + 1, "batch": c[1], "B": c[2], "screen_acc": round(-c[0] * 100, 2), "folder": str(c[3])}
                for i, c in enumerate(cand[:2])]
(E / "selection.json").write_text(json.dumps({"selected": sel, "notes": notes}, indent=1))


def make_run(name, src):
    rows = []
    for k in range(N):
        d = OUT / name / "synth_nn" / f"B{k}"
        d.mkdir(parents=True)
        for f in KEEP:
            if (src / f).is_file():
                shutil.copy2(src / f, d / f)
        rows.append({"nn": name, "B": k, "code": True, "source": str(src)})
    (OUT / name / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (OUT / name / "run_meta.json").write_text(json.dumps({"jobs": N, "run": name, "source": str(src)}, indent=1))


order = ["record"]
make_run("record", REC)
for arm, ss in sel.items():
    for s in ss:
        name = f"{arm}_{s['rank']}"
        make_run(name, Path(s["folder"]))
        order.append(name)
(OUT / "run_order.txt").write_text("\n".join(order) + "\n")
print(f"selected: " + ", ".join(f"{a}: {len(v)}" for a, v in sel.items()) + f"; not eligible {len(notes)}; "
      f"verify runs {len(order)} x {N} = {len(order) * N} trainings -> {OUT}")
