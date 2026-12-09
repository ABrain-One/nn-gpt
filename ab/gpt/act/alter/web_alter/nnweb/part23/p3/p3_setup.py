"""P3 setup (no training): one session of R (record) and V1-V5, 10 trainings each, interleaved, for retrain_exp_e14.py.
Usage: python3 p3_setup.py RECORD_97.py VARIANT_DIR DATAFRAME.df OUT_DIR
All runs use the record's settings (lr 0.01, batch 32, momentum 0.9, dropout 0.2, norm_256_flip); md5 of every model
file is checked against the protocol and recorded in run_meta.json."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

REC, VD, DF, OUT = (Path(a).expanduser() for a in sys.argv[1:5])
if OUT.exists():
    sys.exit(f"{OUT} exists")
R = {"lr": 0.01, "batch": 32, "momentum": 0.9, "dropout": 0.2, "transform": "norm_256_flip"}
EXPECT = {"R": "37e8bbd4", "V1": "ae12ff99", "V2": "ed8f3e8e", "V3": "7fe0e933", "V4": "fa33cb1d", "V5": "842202cd"}
RUNS = [("R", REC)] + [(f"V{i}", VD / f"V{i}.py") for i in range(1, 6)]
for name, f in RUNS:
    h = hashlib.md5(f.read_bytes()).hexdigest()[:8]
    if h != EXPECT[name]:
        sys.exit(f"{name}: md5 {h} != {EXPECT[name]}")
for name, f in RUNS:
    rows = []
    for k in range(10):
        b = OUT / name / "synth_nn" / f"B{k}"
        b.mkdir(parents=True)
        shutil.copy2(f, b / "new_nn.py")
        shutil.copy2(DF, b / "dataframe.df")
        (b / "prm_override.json").write_text(json.dumps(R))
        rows.append({"nn": name, "B": k, "code": True})
    (OUT / name / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (OUT / name / "run_meta.json").write_text(json.dumps({"jobs": 10, "run": name, "prm_override": R,
                                                           "source": str(f), "md5": EXPECT[name]}, indent=1))
(OUT / "run_order.txt").write_text("\n".join(n for n, _ in RUNS) + "\n")
print(f"{OUT}: {len(RUNS)} runs x 10 = {10 * len(RUNS)} trainings; " + " ".join(f"{n} {EXPECT[n]}" for n, _ in RUNS))
