"""E16b setup (no training): 4 runs x 10 trainings for retrain_exp_e14.py.

Usage (on .56): python3 e16b_setup.py MODELS_DIR RECORD_DIR OUT_DIR
MODELS_DIR: the 4 files of e16b_build.py (md5 checked). RECORD_DIR: the record folder (dataframe.df is copied).
Settings: record training (A, D): lr 0.002, batch 64, momentum 0.75, norm_32_flip; e16 training (B, C): the same with
batch 128 (e16_1's own settings). Run order A B C D, interleaved by retrain_exp_e14.py.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

M, REC, OUT = (Path(a).expanduser() for a in sys.argv[1:4])
if OUT.exists():
    sys.exit(f"{OUT} exists")
R64 = {"lr": 0.002, "batch": 64, "momentum": 0.75, "transform": "norm_32_flip"}
R128 = dict(R64, batch=128)
RUNS = [("rec_arch__rec_train", "392818cf", R64), ("e16_arch__e16_train", "85ce5fa1", R128),
        ("rec_arch__e16_train", "b5de218f", R128), ("e16_arch__rec_train", "73ee0d0b", R64)]
for name, md5, prm in RUNS:
    code = (M / f"{name}.py").read_bytes()
    if hashlib.md5(code).hexdigest()[:8] != md5:
        sys.exit(f"{name}: md5 {hashlib.md5(code).hexdigest()[:8]} != {md5}")
    rows = []
    for k in range(10):
        d = OUT / name / "synth_nn" / f"B{k}"
        d.mkdir(parents=True)
        (d / "new_nn.py").write_bytes(code)
        shutil.copy2(REC / "dataframe.df", d / "dataframe.df")
        (d / "prm_override.json").write_text(json.dumps(prm))
        rows.append({"nn": name, "B": k, "code": True})
    (OUT / name / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (OUT / name / "run_meta.json").write_text(json.dumps({"jobs": 10, "run": name, "prm_override": prm}, indent=1))
(OUT / "run_order.txt").write_text("\n".join(n for n, _, _ in RUNS) + "\n")
print(f"{OUT}: 4 runs x 10 = 40 trainings; md5 ok")
