"""P8 stage 2 setup (no training): for each model the best stage-1 setting by accuracy (ties: lower setting number;
only trainings that used their settings), and its default (the record's settings); 10 trainings each, interleaved:
A_def, A_tun, B_def, B_tun (40). Usage: python3 p8_select.py STAGE1 OUT RECORD.py BASE.py DF"""
import ast
import json
import shutil
import sys
from pathlib import Path

S1, OUT, REC, BASE, DF = (Path(a).expanduser() for a in sys.argv[1:6])
if OUT.exists():
    sys.exit(f"{OUT} exists")
DEF = {"lr": 0.01, "batch": 32, "momentum": 0.9, "dropout": 0.2, "transform": "norm_256_flip"}
S = json.loads((S1 / "settings.json").read_text())


def acc(d):
    f = d / "eval_info.json"
    if not f.is_file():
        return None
    p = json.loads(f.read_text())["eval_args"]["prm"]
    p = p if isinstance(p, dict) else ast.literal_eval(p)
    over = json.loads((d / "prm_override.json").read_text())
    return p["accuracy"] * 100 if all(p.get(k) == v for k, v in over.items()) else None


sel = {}
for m in ("A", "B"):
    c = [(-a, i) for i in range(1, 17) if (a := acc(S1 / f"{m}_s{i:02d}" / "synth_nn" / "B0")) is not None]
    c.sort()
    sel[m] = {"setting": c[0][1], "prm": S[c[0][1] - 1], "stage1_acc": round(-c[0][0], 2), "n_ok": len(c)}


def make_run(name, src, prm):
    rows = []
    for k in range(10):
        d = OUT / name / "synth_nn" / f"B{k}"
        d.mkdir(parents=True)
        shutil.copy2(src, d / "new_nn.py")
        shutil.copy2(DF, d / "dataframe.df")
        (d / "prm_override.json").write_text(json.dumps(prm))
        (d / "prm_source.txt").write_text("P8 verify\n")
        rows.append({"nn": name, "B": k, "code": True, "source": str(src)})
    (OUT / name / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (OUT / name / "run_meta.json").write_text(json.dumps({"jobs": 10, "run": name, "source": str(src)}))


OUT.mkdir(parents=True)
for name, src, prm in (("A_def", REC, DEF), ("A_tun", REC, sel["A"]["prm"]), ("B_def", BASE, DEF), ("B_tun", BASE, sel["B"]["prm"])):
    make_run(name, src, prm)
(OUT / "run_order.txt").write_text("A_def\nA_tun\nB_def\nB_tun\n")
(OUT / "selection.json").write_text(json.dumps(sel, indent=1))
print(f"P8 stage 2: 4 runs x 10 -> {OUT}")
