"""P7b verification setup (Amendment 2: the best design of rounds 5-8 per band). From: P7 verification setup on one machine (no training), after its two arms (= e18_select.py 82ad0e7b, one candidate
per arm). Usage: python3 p7_select.py OUT_DIR RECORD_DIR ARM_ROOT [ARM_ROOT ...]
For each arm (ARM_ROOT/g1): the best design by screen accuracy (rounds 1-4; ties: earlier round, lower B; only trainings
that used their settings). Runs: record + one per arm (named by the band, e.g. L1), 10 copies each, interleaved by the
trainer as in E18. Writes OUT_DIR/selection.json."""
import ast
import json
import shutil
import sys
from pathlib import Path

OUT, REC = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
ARMS = [Path(a).expanduser() for a in sys.argv[3:]]
if OUT.exists():
    sys.exit(f"{OUT} exists")
KEEP = ("new_nn.py", "dataframe.df", "prm_override.json", "prm_source.txt")
N = 10


def prm_of(f):
    p = json.loads(f.read_text())["eval_args"]["prm"]
    return p if isinstance(p, dict) else ast.literal_eval(p)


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


sel, order = {}, ["record"]
OUT.mkdir(parents=True)
make_run("record", REC)
for arm in ARMS:
    band = (arm / "band.txt").read_text().strip()
    cand = []
    for r in (5, 6, 7, 8):
        for d in sorted((arm / "g1" / "screen" / f"r{r}" / "s3" / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
            f = d / "eval_info.json"
            if f.is_file():
                prm, over = prm_of(f), json.loads((d / "prm_override.json").read_text())
                if all(prm.get(k) == v for k, v in over.items()):
                    cand.append((-prm["accuracy"], r, int(d.name[1:]), d))
    cand.sort(key=lambda c: c[:3])
    if cand:
        c = cand[0]
        sel[band] = {"round": c[1], "B": c[2], "screen_acc": round(-c[0] * 100, 2), "folder": str(c[3]),
                     "screened": len(cand)}
        make_run(band, c[3])
        order.append(band)
    else:
        sel[band] = None
(OUT / "run_order.txt").write_text("\n".join(order) + "\n")
(OUT / "selection.json").write_text(json.dumps(sel, indent=1))
print(f"P7 verify runs {order} x {N} -> {OUT}")
