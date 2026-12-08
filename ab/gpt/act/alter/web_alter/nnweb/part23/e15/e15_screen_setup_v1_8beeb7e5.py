"""E15: build one screening session for a batch (no training).

Usage: python3 e15_screen_setup.py OUT_DIR RECORD_DIR GEN_DIR_s0 GEN_DIR_s1 GEN_DIR_s2 GEN_DIR_s3
OUT_DIR gets one run per arm (s0..s3: every generated model with code, B numbers kept) and a run "record" (one copy of
the record model folder RECORD_DIR, i.e. new_nn.py + dataframe.df + prm_override.json), plus run_order.txt
(record s0 s1 s2 s3) for retrain_exp_e14.py, which trains one model of each run per round (interleaved).
"""
import json
import shutil
import sys
from pathlib import Path

OUT, REC = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
GENS = dict(zip(("s0", "s1", "s2", "s3"), (Path(a).expanduser() for a in sys.argv[3:7])))
if OUT.exists():
    sys.exit(f"{OUT} exists")
KEEP = ("new_nn.py", "dataframe.df", "prm_override.json", "prm_source.txt")


def copy(src, dst):
    dst.mkdir(parents=True)
    for f in KEEP:
        if (src / f).is_file():
            shutil.copy2(src / f, dst / f)


rows = {}
copy(REC, OUT / "record" / "synth_nn" / "B0")
rows["record"] = [{"nn": "record", "B": 0, "code": True}]
for arm, g in GENS.items():
    rows[arm] = []
    for d in sorted((g / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
        if (d / "new_nn.py").is_file() and (d / "prm_override.json").is_file():
            copy(d, OUT / arm / "synth_nn" / d.name)
            rows[arm].append({"nn": arm, "B": int(d.name[1:]), "code": True, "source": str(d)})
    (OUT / arm / "synth_nn").mkdir(parents=True, exist_ok=True)
for run, rs in rows.items():
    (OUT / run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    (OUT / run / "run_meta.json").write_text(json.dumps({"jobs": len(rs), "run": run}, indent=1))
(OUT / "run_order.txt").write_text("\n".join(["record", "s0", "s1", "s2", "s3"]) + "\n")
print(f"{OUT}: " + ", ".join(f"{k} {len(v)}" for k, v in rows.items()))
