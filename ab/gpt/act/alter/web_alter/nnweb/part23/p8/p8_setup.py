"""P8 stage 1 setup (no training): hyperparameter search for the record (A) and the P5 forced design (B), same settings
for both (protocol P8_protocol.md; Dr. Ignatov 4 Dec, direction 3). Usage: python3 p8_setup.py OUT RECORD.py BASE.py DF
16 settings drawn once with seed 8888: lr log-uniform [0.003, 0.03], momentum uniform [0.80, 0.95], batch from
{16, 32, 64}; dropout 0.2 and transform norm_256_flip fixed (training functions unchanged). One training per model and
setting, interleaved A_s01, B_s01, A_s02, ... (32 trainings). Writes OUT/settings.json."""
import json
import math
import random
import shutil
import sys
from pathlib import Path

OUT, REC, BASE, DF = (Path(a).expanduser() for a in sys.argv[1:5])
if OUT.exists():
    sys.exit(f"{OUT} exists")
rng = random.Random(8888)
S = []
for i in range(16):
    lr = round(math.exp(rng.uniform(math.log(0.003), math.log(0.03))), 5)
    S.append({"lr": lr, "batch": rng.choice([16, 32, 64]), "momentum": round(rng.uniform(0.80, 0.95), 3),
              "dropout": 0.2, "transform": "norm_256_flip"})


def make_run(name, src, prm, n):
    rows = []
    for k in range(n):
        d = OUT / name / "synth_nn" / f"B{k}"
        d.mkdir(parents=True)
        shutil.copy2(src, d / "new_nn.py")
        shutil.copy2(DF, d / "dataframe.df")
        (d / "prm_override.json").write_text(json.dumps(prm))
        (d / "prm_source.txt").write_text("P8 search\n")
        rows.append({"nn": name, "B": k, "code": True, "source": str(src)})
    (OUT / name / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (OUT / name / "run_meta.json").write_text(json.dumps({"jobs": n, "run": name, "source": str(src)}))


OUT.mkdir(parents=True)
order = []
for i, prm in enumerate(S, 1):
    for m, src in (("A", REC), ("B", BASE)):
        make_run(f"{m}_s{i:02d}", src, prm, 1)
        order.append(f"{m}_s{i:02d}")
(OUT / "run_order.txt").write_text("\n".join(order) + "\n")
(OUT / "settings.json").write_text(json.dumps(S, indent=1))
print(f"P8 stage 1: {len(order)} trainings -> {OUT}")
