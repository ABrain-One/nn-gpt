"""E19c setup (no training): fresh-session confirmation of the E19 refinement ladder, for retrain_exp_e14.py.

Usage (on .56): python3 e19c_setup.py E19_ROOT OUT_DIR
Runs (md5 checked): e17_2 (~/E17_candidates/e17_2.py ec48a8b6), step1 (E18 generation-4 base 2d342668), then
step2, step3, ... = the accepted E19 bases in generation order (E19_ROOT/g*/decision.json next_base; md5 recorded).
All lr 0.002, batch 128, momentum 0.75, norm_32_flip; dataframe.df from the Gate 1 record folder; 10 trainings each,
interleaved. Builds nothing if E19 has not 4 decisions or none was accepted (protocol).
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
if len(gens) != 4:
    sys.exit(f"{len(gens)} decisions found, E19 has 4 generations; run after generation 4")
steps = [Path(json.loads(f.read_text())["next_base"]) for f in gens if json.loads(f.read_text()).get("accepted")]
if not steps:
    sys.exit("no generation accepted: the refinement ladder stalls at step1; E19c is not built (protocol)")
RUNS = [("e17_2", H / "E17_candidates/e17_2.py", "ec48a8b6"),
        ("step1", H / "E18_qwen38_architecture-ladder_fixed-recipe_1epoch/g4/verify/cand_1/synth_nn/B0/new_nn.py", "2d342668")]
RUNS += [(f"step{i}", p, None) for i, p in enumerate(steps, 2)]
meta = []
for name, f, md5 in RUNS:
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
                                                           "source": str(f), "md5": h}, indent=1))
    meta.append(f"{name} {h} {f}")
(OUT / "run_order.txt").write_text("\n".join(n for n, _, _ in RUNS) + "\n")
print(f"{OUT}: {len(RUNS)} runs x 10 = {10 * len(RUNS)} trainings\n" + "\n".join(meta))
