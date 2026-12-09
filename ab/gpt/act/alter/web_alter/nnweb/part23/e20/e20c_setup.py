"""E20c setup (no training): fresh-session confirmation of the E20 ladder, for retrain_exp_e14.py.

Usage (on .56): python3 e20c_setup.py E20_ROOT OUT_DIR
Runs (md5 checked): step3 (E19 g3 base, 2d3b5b81), then e20_1, e20_2, ... = the accepted E20 bases in generation order
(E20_ROOT/g*/decision.json next_base; md5 and the arm it came from recorded). All lr 0.002, batch 128, momentum 0.75,
norm_32_flip; dataframe.df from the Gate 1 record folder; 10 trainings each, interleaved. Builds nothing if E20 does
not have 3 decisions or none was accepted (protocol).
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
R128 = {"lr": 0.002, "batch": 128, "momentum": 0.75, "transform": "norm_32_flip"}
gens = sorted(ROOT.glob("g*/decision.json"), key=lambda p: int(p.parent.name[1:]))
if len(gens) != 3:
    sys.exit(f"{len(gens)} decisions found, E20 has 3 generations; run after generation 3")
steps = []
for f in gens:
    d = json.loads(f.read_text())
    if d.get("accepted"):
        steps.append((Path(d["next_base"]), d["best"].split("_")[0]))
if not steps:
    sys.exit("no generation accepted: the E20 ladder stalls at step3; E20c is not built (protocol)")
RUNS = [("step3", H / "E19_qwen38_refinement-ladder_fixed-recipe_1epoch/g3/verify/cand_1/synth_nn/B0/new_nn.py",
         "2d3b5b81", "E19")]
RUNS += [(f"e20_{i}", p, None, arm) for i, (p, arm) in enumerate(steps, 1)]
meta = []
for name, f, md5, arm in RUNS:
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
        (d / "prm_override.json").write_text(json.dumps(R128))
        rows.append({"nn": name, "B": k, "code": True})
    (OUT / name / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (OUT / name / "run_meta.json").write_text(json.dumps({"jobs": 10, "run": name, "prm_override": R128,
                                                           "source": str(f), "md5": h, "arm": arm}, indent=1))
    meta.append(f"{name} {h} {arm} {f}")
(OUT / "run_order.txt").write_text("\n".join(n for n, _, _, _ in RUNS) + "\n")
print(f"{OUT}: {len(RUNS)} runs x 10 = {10 * len(RUNS)} trainings\n" + "\n".join(meta))
