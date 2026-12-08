"""E18L setup (no training): 50-epoch check of the from-scratch ladder, for retrain_exp_e14.py --epochs 50.

Usage (on .57): python3 e18l_setup.py OUT_DIR STEP1.py
Runs (md5 checked), 3 trainings each, interleaved: A_record (392818cf, batch 64), C (b5de218f), e17_2 (ec48a8b6),
step1 (2d342668, the E18 generation-4 base), all others batch 128; lr 0.002, momentum 0.75, norm_32_flip; training
functions as in the files (record: AdamW constant lr; C, e17_2, step1: AdamW with a cosine schedule built anew in
every learn() call, i.e. one cosine cycle per epoch). dataframe.df from the Gate 1 record folder on .57.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

OUT, STEP1 = (Path(a).expanduser() for a in sys.argv[1:3])
if OUT.exists():
    sys.exit(f"{OUT} exists")
H = Path.home()
REC = H / "E14_gate1_record-vs-top5_1epoch/record/synth_nn/B0"
R64 = {"lr": 0.002, "batch": 64, "momentum": 0.75, "transform": "norm_32_flip"}
R128 = dict(R64, batch=128)
RUNS = [("A_record", H / "e16b/models/rec_arch__rec_train.py", "392818cf", R64),
        ("C", H / "e16b/models/rec_arch__e16_train.py", "b5de218f", R128),
        ("e17_2", H / "E17_candidates/e17_2.py", "ec48a8b6", R128),
        ("step1", STEP1, "2d342668", R128)]
for name, f, md5, prm in RUNS:
    code = f.read_bytes()
    if hashlib.md5(code).hexdigest()[:8] != md5:
        sys.exit(f"{name}: md5 {hashlib.md5(code).hexdigest()[:8]} != {md5}")
for name, f, md5, prm in RUNS:
    rows = []
    for k in range(3):
        d = OUT / name / "synth_nn" / f"B{k}"
        d.mkdir(parents=True)
        (d / "new_nn.py").write_bytes(f.read_bytes())
        shutil.copy2(REC / "dataframe.df", d / "dataframe.df")
        (d / "prm_override.json").write_text(json.dumps(prm))
        rows.append({"nn": name, "B": k, "code": True})
    (OUT / name / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (OUT / name / "run_meta.json").write_text(json.dumps({"jobs": 3, "run": name, "prm_override": prm, "md5": md5}, indent=1))
(OUT / "run_order.txt").write_text("\n".join(n for n, _, _, _ in RUNS) + "\n")
print(f"{OUT}: 4 runs x 3 = 12 trainings (50 epochs); md5 ok")
