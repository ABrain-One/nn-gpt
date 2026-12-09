"""P13c setup (no training) = p12c_setup.py (aca90b26) with the P13 base (a4cd92b8) as the run "record".
Usage: python3 p13c_setup.py VERIFY_DIR/decision.json OUT_DIR BASE_P13.py DATAFRAME.df
Runs: base and every accepted arm's design, settings as in the verification, 10 trainings each, interleaved."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

DEC, OUT, REC, DF = (Path(a).expanduser() for a in sys.argv[1:5])
if OUT.exists():
    sys.exit(f"{OUT} exists")
d = json.loads(DEC.read_text())
acc = {b: Path(x["file"]) for b, x in d["bands"].items() if x["accepted"]}
if not acc:
    sys.exit("nothing accepted: P7c is not built (protocol)")
R = {"lr": 0.01, "batch": 32, "momentum": 0.9, "dropout": 0.2, "transform": "norm_256_flip"}
if hashlib.md5(REC.read_bytes()).hexdigest()[:8] != "a4cd92b8":
    sys.exit("base md5")
order = ["record"] + sorted(acc)
for name in order:
    f = REC if name == "record" else acc[name]
    if name != "record" and json.loads((f.parent / "prm_override.json").read_text()) != R:
        sys.exit(f"{name}: not the record's settings")
    for k in range(10):
        b = OUT / name / "synth_nn" / f"B{k}"
        b.mkdir(parents=True)
        shutil.copy2(f, b / "new_nn.py")
        shutil.copy2(DF, b / "dataframe.df")
        (b / "prm_override.json").write_text(json.dumps(R))
        (b / "prm_source.txt").write_text("P13c: fixed settings\n")
    (OUT / name / "results.jsonl").write_text("".join(json.dumps({"nn": name, "B": k, "code": True}) + "\n"
                                                      for k in range(10)))
    (OUT / name / "run_meta.json").write_text(json.dumps({"jobs": 10, "run": name, "source": str(f)}))
(OUT / "run_order.txt").write_text("\n".join(order) + "\n")
print(f"P13c: {order}, 10 each -> {OUT}")
