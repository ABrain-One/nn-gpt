"""E18c setup (no training): fresh-session confirmation of the E18 ladder, for retrain_exp_e14.py.

Usage (on .56): python3 e18c_setup.py E18_ROOT OUT_DIR
Runs (md5 checked): A_record (~/e16b/models/rec_arch__rec_train.py 392818cf, batch 64), C (rec_arch__e16_train.py
b5de218f, batch 128), e17_2 (~/E17_candidates/e17_2.py ec48a8b6, batch 128), then step1, step2, ... = the accepted
bases of E18 in generation order (E18_ROOT/g*/decision.json next_base; md5 recorded in run_meta.json), batch 128.
All lr 0.002, momentum 0.75, norm_32_flip; dataframe.df from the Gate 1 record folder; 10 trainings each, interleaved.
If no generation was accepted, nothing is built (protocol: the ladder stalls at e17_2).
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT, OUT = (Path(a).expanduser() for a in sys.argv[1:3])
if OUT.exists():
    sys.exit(f"{OUT} exists")
H = Path.home()
REC = H / "E14_gate1A_record-vs-top5-same-recipe_1epoch/record/synth_nn/B0"
R64 = {"lr": 0.002, "batch": 64, "momentum": 0.75, "transform": "norm_32_flip"}
R128 = dict(R64, batch=128)
gens = sorted(ROOT.glob("g*/decision.json"), key=lambda p: int(p.parent.name[1:]))
if len(gens) != 5:
    sys.exit(f"{len(gens)} decisions found, E18 has 5 generations; run after generation 5")
steps = []
for f in gens:
    d = json.loads(f.read_text())
    if d.get("accepted"):
        steps.append((f.parent.name, Path(d["next_base"])))
if not steps:
    sys.exit("no generation accepted: the ladder stalls at e17_2; E18c is not built (protocol)")
RUNS = [("A_record", H / "e16b/models/rec_arch__rec_train.py", "392818cf", R64),
        ("C", H / "e16b/models/rec_arch__e16_train.py", "b5de218f", R128),
        ("e17_2", H / "E17_candidates/e17_2.py", "ec48a8b6", R128)]
RUNS += [(f"step{i}", p, None, R128) for i, (_, p) in enumerate(steps, 1)]
meta = []
for name, f, md5, prm in RUNS:
    code = f.read_bytes()
    h = hashlib.md5(code).hexdigest()[:8]
    if md5 and h != md5:
        sys.exit(f"{name}: md5 {h} != {md5}")
    rows = []
    for k in range(10):
        d = OUT / name / "synth_nn" / f"B{k}"
        d.mkdir(parents=True)
        (d / "new_nn.py").write_bytes(code)
        shutil.copy2(REC / "dataframe.df", d / "dataframe.df")
        (d / "prm_override.json").write_text(json.dumps(prm))
        rows.append({"nn": name, "B": k, "code": True})
    (OUT / name / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (OUT / name / "run_meta.json").write_text(json.dumps({"jobs": 10, "run": name, "prm_override": prm,
                                                           "source": str(f), "md5": h}, indent=1))
    meta.append(f"{name} {h} {f}")
(OUT / "run_order.txt").write_text("\n".join(n for n, _, _, _ in RUNS) + "\n")
print(f"{OUT}: {len(RUNS)} runs x 10 = {10 * len(RUNS)} trainings\n" + "\n".join(meta))
