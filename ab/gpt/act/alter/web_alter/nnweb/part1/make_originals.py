"""Build a run folder of UNCHANGED originals from a generated run, for retrain_exp.py --originals.
For every job of SOURCE with code: synth_nn/B<i>/new_nn.py = that job's original_*.py (the LEMUR model the LLM started
from), plus dataframe.df and original_*.py; results.jsonl gets the same rows with code=True. So every sample of a
network is one more training of the same original (training repeats), aligned by B with SOURCE.
Usage: python ~/thesis_evidence/make_originals.py ~/oracle/gen_forced ~/oracle/gen_originals
"""
import json
import shutil
import sys
from pathlib import Path
 
src, dst = (Path(x).expanduser() for x in sys.argv[1:3])
if dst.exists():
    sys.exit(f"{dst} exists")
rows, out = [json.loads(l) for l in (src / "results.jsonl").read_text().splitlines() if l.strip()], []
for r in rows:
    s = src / "synth_nn" / f"B{r['B']}"
    o = sorted(s.glob("original_*.py")) if s.is_dir() else []
    if not o or not (s / "dataframe.df").exists():
        print(f"skip B{r['B']} {r['nn']}: no original_*.py or dataframe.df")
        continue
    d = dst / "synth_nn" / f"B{r['B']}"
    d.mkdir(parents=True)
    shutil.copy2(o[0], d / "new_nn.py")
    shutil.copy2(o[0], d / o[0].name)
    shutil.copy2(s / "dataframe.df", d / "dataframe.df")
    out.append(dict(B=r["B"], nn=r["nn"], sample=r.get("sample"), code=True, original=True))
(dst / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
meta = dict(experiment="originals", condition="original", source=str(src), jobs=len(out))
(dst / "run_meta.json").write_text(json.dumps(meta, indent=1))
print(f"{len(out)} originals -> {dst} ({len({r['nn'] for r in out})} networks)")
