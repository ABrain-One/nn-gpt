"""P2c setup (no training): fresh-session confirmation of the accepted P2 design against the record.
Usage: python3 p2c_setup.py G1/decision.json OUT_DIR
Runs record (~/p0/record_97.py, md5 37e8bbd4) and p2_accepted (decision next_base with its prm_override.json), both
with the record's settings (P2 fixes them), dataframe.df from the record's Gate 1 folder; 10 trainings each,
interleaved (run_order: record, p2_accepted). Refuses if nothing was accepted or OUT_DIR exists."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

DEC, OUT = (Path(a).expanduser() for a in sys.argv[1:3])
if OUT.exists():
    sys.exit(f"{OUT} exists")
d = json.loads(DEC.read_text())
if not d.get("accepted"):
    sys.exit("nothing accepted: P2c is not built (protocol)")
H = Path.home()
DF = H / "E14_gate1_record-vs-top5_1epoch/record/synth_nn/B0/dataframe.df"
R = {"lr": 0.01, "batch": 32, "momentum": 0.9, "dropout": 0.2, "transform": "norm_256_flip"}
nb = Path(d["next_base"])
over = json.loads((nb.parent / "prm_override.json").read_text())
if over != R:
    sys.exit(f"accepted design has settings {over}, not the record's")
RUNS = [("record", H / "p0/record_97.py", "37e8bbd4"), ("p2_accepted", nb, None)]
meta = []
for name, f, md5 in RUNS:
    code = f.read_bytes()
    h = hashlib.md5(code).hexdigest()[:8]
    if md5 and h != md5:
        sys.exit(f"{name}: md5 {h} != {md5}")
    rows = []
    for k in range(10):
        b = OUT / name / "synth_nn" / f"B{k}"
        b.mkdir(parents=True)
        (b / "new_nn.py").write_bytes(code)
        shutil.copy2(DF, b / "dataframe.df")
        (b / "prm_override.json").write_text(json.dumps(R))
        rows.append({"nn": name, "B": k, "code": True})
    (OUT / name / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (OUT / name / "run_meta.json").write_text(json.dumps({"jobs": 10, "run": name, "prm_override": R,
                                                           "source": str(f), "md5": h}, indent=1))
    meta.append(f"{name} {h} {f}")
(OUT / "run_order.txt").write_text("record\np2_accepted\n")
print(f"{OUT}: 2 runs x 10 = 20 trainings\n" + "\n".join(meta))
