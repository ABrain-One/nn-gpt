"""P0 setup (no training): the NN Dataset pretrained record retrained as is, 10 trainings for retrain_exp_e14.py.

Usage (on .57): python3 p0_setup.py OUT_DIR CODE.py DATAFRAME_DIR
Run "record97": rl-bb-init-9afa16ef0a594d169de27b3937e62168 (code from the installed NN Dataset 2.2.13, md5 checked
37e8bbd4) with its database settings: lr 0.01, batch 32, momentum 0.9, dropout 0.2, norm_256_flip. dataframe.df from
DATAFRAME_DIR (a record folder built by e14_gate1_setup.py; its settings are overridden by prm_override.json).
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

OUT, CODE, DF = (Path(a).expanduser() for a in sys.argv[1:4])
if OUT.exists():
    sys.exit(f"{OUT} exists")
code = CODE.read_bytes()
if hashlib.md5(code).hexdigest()[:8] != "37e8bbd4":
    sys.exit(f"code md5 {hashlib.md5(code).hexdigest()[:8]} != 37e8bbd4")
PRM = {"lr": 0.01, "batch": 32, "momentum": 0.9, "dropout": 0.2, "transform": "norm_256_flip"}
name, rows = "record97", []
for k in range(10):
    d = OUT / name / "synth_nn" / f"B{k}"
    d.mkdir(parents=True)
    (d / "new_nn.py").write_bytes(code)
    shutil.copy2(DF / "dataframe.df", d / "dataframe.df")
    (d / "prm_override.json").write_text(json.dumps(PRM))
    rows.append({"nn": name, "B": k, "code": True})
(OUT / name / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
(OUT / name / "run_meta.json").write_text(json.dumps({"jobs": 10, "run": name, "prm_override": PRM}, indent=1))
(OUT / "run_order.txt").write_text(name + "\n")
print(f"{OUT}: 1 run x 10 trainings; md5 ok")
