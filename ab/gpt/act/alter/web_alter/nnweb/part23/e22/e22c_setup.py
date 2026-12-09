"""E22c setup (no training): fresh-session confirmation of the accepted E22 candidate against the record.

Usage: python3 e22c_setup.py E22_ROOT OUT_DIR
Runs record (E22_ROOT/bar, md5 37e8bbd4) and the accepted candidate (decision.json next_base; its run name kept), 10
trainings each with the record's settings, for retrain_exp_e14.py --epochs 1 (interleaved). Builds nothing if E22 was
not accepted.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT, OUT = (Path(a).expanduser() for a in sys.argv[1:3])
if OUT.exists():
    sys.exit(f"{OUT} exists")
dec = json.loads((ROOT / "decision.json").read_text())
if not dec.get("accepted"):
    sys.exit("E22 was not accepted: no E22c (protocol)")
bar = ROOT / "bar"
if hashlib.md5((bar / "new_nn.py").read_bytes()).hexdigest()[:8] != "37e8bbd4":
    sys.exit("record md5")
cand = Path(dec["next_base"]).parent
meta = []
for name, src in (("record", bar), (dec["best"], cand)):
    rows = []
    for k in range(10):
        d = OUT / name / "synth_nn" / f"B{k}"
        d.mkdir(parents=True)
        for f in ("new_nn.py", "dataframe.df", "prm_override.json", "evidence.json"):
            if (src / f).is_file():
                shutil.copy2(src / f, d / f)
        rows.append({"nn": name, "B": k, "code": True, "source": str(src)})
    (OUT / name / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    h = hashlib.md5((src / "new_nn.py").read_bytes()).hexdigest()[:8]
    (OUT / name / "run_meta.json").write_text(json.dumps({"jobs": 10, "run": name, "source": str(src), "md5": h}, indent=1))
    meta.append(f"{name} {h} {src}")
(OUT / "run_order.txt").write_text(f"record\n{dec['best']}\n")
print(f"{OUT}: 2 runs x 10 = 20 trainings\n" + "\n".join(meta))
