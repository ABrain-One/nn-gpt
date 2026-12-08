"""E17c setup (no training): fresh-session confirmation, 4 runs x 10 trainings for retrain_exp_e14.py.

Usage (on .56): python3 e17c_setup.py OUT_DIR
Runs (md5 checked): A record as is (~/e16b/models/rec_arch__rec_train.py, 392818cf, batch 64); C record architecture +
E16 recipe (~/e16b/models/rec_arch__e16_train.py, b5de218f, batch 128); e17_1 (~/E17_candidates/e17_1.py, c00c677b,
batch 128); e17_2 (~/E17_candidates/e17_2.py, ec48a8b6, batch 128). All lr 0.002, momentum 0.75, norm_32_flip;
dataframe.df from the record folder. Run order A C e17_1 e17_2, interleaved.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

OUT = Path(sys.argv[1]).expanduser()
if OUT.exists():
    sys.exit(f"{OUT} exists")
H = Path.home()
REC = H / "E14_gate1A_record-vs-top5-same-recipe_1epoch/record/synth_nn/B0"
R64 = {"lr": 0.002, "batch": 64, "momentum": 0.75, "transform": "norm_32_flip"}
R128 = dict(R64, batch=128)
RUNS = [("A_record", H / "e16b/models/rec_arch__rec_train.py", "392818cf", R64),
        ("C_record_arch_new_recipe", H / "e16b/models/rec_arch__e16_train.py", "b5de218f", R128),
        ("e17_1", H / "E17_candidates/e17_1.py", "c00c677b", R128),
        ("e17_2", H / "E17_candidates/e17_2.py", "ec48a8b6", R128)]
for name, f, md5, prm in RUNS:
    code = f.read_bytes()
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
(OUT / "run_order.txt").write_text("\n".join(n for n, _, _, _ in RUNS) + "\n")
print(f"{OUT}: 4 runs x 10 = 40 trainings; md5 ok")
