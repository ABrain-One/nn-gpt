"""E16 selection and verification setup (no training), after the 4 rounds.

Usage (on .56): python3 e16_select.py E16_DIR E15_DIR RECORD_DIR
Candidates: the 2 best E16 proposals by screen accuracy (rounds 1-4; ties: earlier round, lower B; only trainings that
used their settings) and the incumbent E15 s3_1 (from E15_DIR/selection.json). Builds E16_DIR/verify with runs record,
e16_1, e16_2, e15_s3_1, each 10 copies, interleaved, and writes E16_DIR/selection.json.
"""
import ast
import json
import shutil
import sys
from pathlib import Path

E, E15, REC = (Path(a).expanduser() for a in sys.argv[1:4])
OUT = E / "verify"
if OUT.exists():
    sys.exit(f"{OUT} exists")
KEEP = ("new_nn.py", "dataframe.df", "prm_override.json", "prm_source.txt")
N = 10


def prm_of(f):
    p = json.loads(f.read_text())["eval_args"]["prm"]
    return p if isinstance(p, dict) else ast.literal_eval(p)


cand, notes = [], []
for r in (1, 2, 3, 4):
    for d in sorted((E / "screen" / f"r{r}" / "s3" / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
        f = d / "eval_info.json"
        if not f.is_file():
            continue
        prm, over = prm_of(f), json.loads((d / "prm_override.json").read_text())
        if any(prm.get(k) != v for k, v in over.items()):
            notes.append(f"r{r} {d.name}: not run with its settings")
            continue
        cand.append((-prm["accuracy"], r, int(d.name[1:]), d))
cand.sort(key=lambda c: c[:3])
inc = [s for s in json.loads((E15 / "selection.json").read_text())["selected"]["s3"] if s["rank"] == 1][0]
sel = {"e16_1": None, "e16_2": None}
for i, c in enumerate(cand[:2]):
    sel[f"e16_{i + 1}"] = {"round": c[1], "B": c[2], "screen_acc": round(-c[0] * 100, 2), "folder": str(c[3])}
sel["e15_s3_1"] = {"from": "E15 selection s3 rank 1", **inc}
(E / "selection.json").write_text(json.dumps({"selected": sel, "notes": notes, "screened": len(cand)}, indent=1))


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
for name, s in sel.items():
    if s:
        make_run(name, Path(s["folder"]))
        order.append(name)
(OUT / "run_order.txt").write_text("\n".join(order) + "\n")
print(f"E16 screened (eligible) {len(cand)}, not eligible {len(notes)}; verify runs {len(order)} x {N} -> {OUT}")
