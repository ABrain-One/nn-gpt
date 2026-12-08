"""P11 session setup (no training): every cell in CELLS_DIR (R, Rrec, B3, S, Srec, CX and N if built), 10 trainings each,
interleaved by the trainer (run_order as below), record's settings for all (lr 0.01, batch 32, momentum 0.9,
dropout 0.2, norm_256_flip), one epoch. Usage: python3 p11_setup.py CELLS_DIR DATAFRAME.df OUT_DIR [N_PER_CELL]
Also used for P11c (fresh-session confirmation) with a CELLS_DIR holding R and the winning cells only."""
import json
import shutil
import sys
from pathlib import Path

CELLS, DF, OUT = (Path(a).expanduser() for a in sys.argv[1:4])
NPC = int(sys.argv[4]) if len(sys.argv) > 4 else 10
if OUT.exists():
    sys.exit(f"{OUT} exists")
ORDER = [c for c in ("R", "Rrec", "B3", "S", "Srec", "CX", "N") if (CELLS / f"{c}.py").is_file()]
P = {"lr": 0.01, "batch": 32, "momentum": 0.9, "dropout": 0.2, "transform": "norm_256_flip"}
for run in ORDER:
    for k in range(NPC):
        b = OUT / run / "synth_nn" / f"B{k}"
        b.mkdir(parents=True)
        shutil.copy2(CELLS / f"{run}.py", b / "new_nn.py")
        shutil.copy2(DF, b / "dataframe.df")
        (b / "prm_override.json").write_text(json.dumps(P))
        (b / "prm_source.txt").write_text("record settings (P11)\n")
    (OUT / run / "results.jsonl").write_text("".join(json.dumps({"nn": run, "B": k, "code": True}) + "\n" for k in range(NPC)))
    (OUT / run / "run_meta.json").write_text(json.dumps({"jobs": NPC, "run": run}))
(OUT / "run_order.txt").write_text("\n".join(ORDER) + "\n")
print(f"P11 session: {ORDER} x {NPC} -> {OUT}")
