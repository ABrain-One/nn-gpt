"""P10 session setup (no training): runs R, A, S, 10 trainings each, interleaved by the trainer (run_order R A S), the
record's settings for all (lr 0.01, batch 32, momentum 0.9, dropout 0.2, norm_256_flip), one epoch.
Usage: python3 p10_setup.py CELLS_DIR DATAFRAME.df OUT_DIR"""
import json
import shutil
import sys
from pathlib import Path

CELLS, DF, OUT = (Path(a).expanduser() for a in sys.argv[1:4])
if OUT.exists():
    sys.exit(f"{OUT} exists")
R = {"lr": 0.01, "batch": 32, "momentum": 0.9, "dropout": 0.2, "transform": "norm_256_flip"}
for run in ("R", "A", "S"):
    for k in range(10):
        b = OUT / run / "synth_nn" / f"B{k}"
        b.mkdir(parents=True)
        shutil.copy2(CELLS / f"{run}.py", b / "new_nn.py")
        shutil.copy2(DF, b / "dataframe.df")
        (b / "prm_override.json").write_text(json.dumps(R))
        (b / "prm_source.txt").write_text("record: fixed (P10)\n")
    (OUT / run / "results.jsonl").write_text("".join(json.dumps({"nn": run, "B": k, "code": True}) + "\n" for k in range(10)))
    (OUT / run / "run_meta.json").write_text(json.dumps({"jobs": 10, "run": run}))
(OUT / "run_order.txt").write_text("R\nA\nS\n")
print(f"P10 session: R A S x 10 -> {OUT}")
