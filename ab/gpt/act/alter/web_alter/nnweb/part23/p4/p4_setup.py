"""P4 setup (no training): one session, cells A, B, C, D, 15 trainings each, interleaved, for retrain_exp_e14.py.
Usage: python3 p4_setup.py VARIANT_DIR DATAFRAME.df OUT_DIR. All cells use the record's settings."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

VD, DF, OUT = (Path(a).expanduser() for a in sys.argv[1:4])
if OUT.exists():
    sys.exit(f"{OUT} exists")
R = {"lr": 0.01, "batch": 32, "momentum": 0.9, "dropout": 0.2, "transform": "norm_256_flip"}
EXPECT = {"A": "37e8bbd4", "B": "0f9a1f4b", "C": "ae12ff99", "D": "af697a23"}
N = 15
for k, h in EXPECT.items():
    got = hashlib.md5((VD / f"{k}.py").read_bytes()).hexdigest()[:8]
    if got != h:
        sys.exit(f"{k}: md5 {got} != {h}")
for k in EXPECT:
    rows = []
    for i in range(N):
        b = OUT / k / "synth_nn" / f"B{i}"
        b.mkdir(parents=True)
        shutil.copy2(VD / f"{k}.py", b / "new_nn.py")
        shutil.copy2(DF, b / "dataframe.df")
        (b / "prm_override.json").write_text(json.dumps(R))
        rows.append({"nn": k, "B": i, "code": True})
    (OUT / k / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (OUT / k / "run_meta.json").write_text(json.dumps({"jobs": N, "run": k, "prm_override": R, "md5": EXPECT[k]}, indent=1))
(OUT / "run_order.txt").write_text("A\nB\nC\nD\n")
print(f"{OUT}: 4 cells x {N} = {4 * N} trainings; " + " ".join(f"{k} {h}" for k, h in EXPECT.items()))
