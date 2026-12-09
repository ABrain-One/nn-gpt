"""P6c setup (no training): fresh-session confirmation of an accepted P6 design against the record (= p2c_setup.py
cc3adf0e with paths as arguments). Usage: python3 p5c_setup.py G1/decision.json OUT_DIR RECORD_97.py DATAFRAME.df
Runs record (md5 37e8bbd4) and p6_accepted, record's settings for both, 10 trainings each, interleaved."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

DEC, OUT, REC, DF = (Path(a).expanduser() for a in sys.argv[1:5])
if OUT.exists():
    sys.exit(f"{OUT} exists")
d = json.loads(DEC.read_text())
if not d.get("accepted"):
    sys.exit("nothing accepted: P6c is not built (protocol)")
R = {"lr": 0.01, "batch": 32, "momentum": 0.9, "dropout": 0.2, "transform": "norm_256_flip"}
nb = Path(d["next_base"])
if json.loads((nb.parent / "prm_override.json").read_text()) != R:
    sys.exit("accepted design does not have the record's settings")
if hashlib.md5(REC.read_bytes()).hexdigest()[:8] != "37e8bbd4":
    sys.exit("record md5")
for name, f in (("record", REC), ("p6_accepted", nb)):
    for k in range(10):
        b = OUT / name / "synth_nn" / f"B{k}"
        b.mkdir(parents=True)
        shutil.copy2(f, b / "new_nn.py")
        shutil.copy2(DF, b / "dataframe.df")
        (b / "prm_override.json").write_text(json.dumps(R))
        (b / "prm_source.txt").write_text("record: fixed (P6)\n")
    (OUT / name / "results.jsonl").write_text("".join(json.dumps({"nn": name, "B": k, "code": True}) + "\n"
                                                      for k in range(10)))
    (OUT / name / "run_meta.json").write_text(json.dumps({"jobs": 10, "run": name, "source": str(f)}))
(OUT / "run_order.txt").write_text("record\np6_accepted\n")
print(f"P6c: record + p6_accepted ({nb}), 10 each -> {OUT}")
