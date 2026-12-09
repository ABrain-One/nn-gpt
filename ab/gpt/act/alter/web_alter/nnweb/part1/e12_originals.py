"""E12: a run folder of UNCHANGED originals with R trainings per network, for retrain_exp.py --originals.
For each network that has a job with code in any of the given generation runs, the first such job (runs in the given
order, lowest B) supplies original_*.py and dataframe.df; synth_nn/B<i>/new_nn.py = that original, R times.
Usage: python e12_originals.py R OUT RUN [RUN ...]"""
import json
import shutil
import sys
from pathlib import Path

R, dst, runs = int(sys.argv[1]), Path(sys.argv[2]).expanduser(), [Path(x).expanduser() for x in sys.argv[3:]]
if dst.exists():
    sys.exit(f"{dst} exists")
src = {}
for run in runs:
    for line in (run / "results.jsonl").read_text().splitlines():
        r = json.loads(line) if line.strip() else None
        if not r or r["nn"] in src:
            continue
        d = run / "synth_nn" / f"B{r['B']}"
        o = sorted(d.glob("original_*.py")) if d.is_dir() else []
        if o and (d / "dataframe.df").exists():
            src[r["nn"]] = (o[0], d / "dataframe.df", f"{run.name} B{r['B']}")
rows, b = [], 0
for nn in sorted(src):
    o, df, origin = src[nn]
    for k in range(R):
        d = dst / "synth_nn" / f"B{b}"
        d.mkdir(parents=True)
        shutil.copy2(o, d / "new_nn.py")
        shutil.copy2(o, d / o.name)
        shutil.copy2(df, d / "dataframe.df")
        rows.append(dict(B=b, nn=nn, sample=k, code=True, original=True, source=origin))
        b += 1
(dst / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
(dst / "run_meta.json").write_text(json.dumps(dict(experiment="e12-originals", repeats=R, networks=len(src),
                                                   jobs=len(rows), sources=[str(r) for r in runs]), indent=1))
print(f"[e12] originals: {len(src)} networks x {R} -> {dst}")
