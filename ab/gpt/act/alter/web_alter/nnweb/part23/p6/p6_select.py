"""P6 selection (= e18_select.py 82ad0e7b with a fourth run: record = the dataset's record (RECORD_DIR), base = the P6
base (BAR_DIR, P5 forced cand_1), cand_1, cand_2; 10 trainings each, interleaved). Usage: python3 p6_select.py E BAR_DIR RECORD_DIR

Original: E18 selection and verification setup for one generation (no training), after its 4 rounds. = e17_select.py
(fc1a970e) with the candidates named cand_1, cand_2 instead of e17_1, e17_2.

Usage (on .56): python3 e17_select.py E17_DIR BAR_DIR
Candidates: the 2 best E17 proposals by screen accuracy (rounds 1-4; ties: earlier round, lower B; only trainings that
used their settings). Builds E17_DIR/verify with runs record (= the bar, E16b model C, fixed training), e17_1, e17_2,
each 10 copies, interleaved, and writes E17_DIR/selection.json. (From e16_select.py 13044b6b without the incumbent.)
"""
import ast
import json
import shutil
import sys
from pathlib import Path

E, BAR, REC = (Path(a).expanduser() for a in sys.argv[1:4])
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
sel = {"cand_1": None, "cand_2": None}
for i, c in enumerate(cand[:2]):
    sel[f"cand_{i + 1}"] = {"round": c[1], "B": c[2], "screen_acc": round(-c[0] * 100, 2), "folder": str(c[3])}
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


order = ["record", "base"]
make_run("record", REC)
make_run("base", BAR)
for name, s in sel.items():
    if s:
        make_run(name, Path(s["folder"]))
        order.append(name)
(OUT / "run_order.txt").write_text("\n".join(order) + "\n")
print(f"P6 screened (eligible) {len(cand)}, not eligible {len(notes)}; verify runs {len(order)} x {N} -> {OUT}")
