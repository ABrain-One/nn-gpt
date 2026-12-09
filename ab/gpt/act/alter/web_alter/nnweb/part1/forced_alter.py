"""Forced-plan test (step 3b): the Exp 3 pipeline with stage 1 replaced by a fixed, known-good plan per network.
 
Stage 2 (implement, smoke test, repairs) is the unchanged Exp 3 code; it receives the plan exactly as Exp 3's stage 1
would hand it over ("Change / Where / Modules / Why" under the same PLAN_HEADER). The LLM cannot choose its own change,
so a result measures whether the knowledge helps once it is applied, not whether the LLM uses a note.
Compared with the oracle run's base (same set, seeds, settings), both re-trained interleaved in one session.
Writes stage1/B<i>.json with forced=True, and adds forced_plans (path + md5) to run_meta.json.
Usage (from ~/nn-gpt, venv active):
  python ~/thesis_evidence/forced_alter.py --plans ~/oracle/forced_plans.json --set ~/oracle/set_oracle.csv \
      --vllm_url http://132.187.14.67:30004/v1 --samples 5 --seed 7000 --out ~/oracle --name gen_forced
"""
import hashlib
import json
import sys
from pathlib import Path
 
sys.path.insert(0, str(Path.cwd()))
from ab.gpt.util.knowledge.exp3 import staged_alter as sa  # noqa: E402
 
args = sys.argv[1:]
if "--plans" not in args:
    sys.exit("--plans PLANS.json is required")
i = args.index("--plans")
PLANS_PATH = Path(args[i + 1]).expanduser()
del args[i:i + 2]
PLANS = json.loads(PLANS_PATH.read_text())
 
 
def forced_stage1(backend, job, out_dir, idx, a):
    nn = job["row"]["nn"]
    p = PLANS.get(nn) or PLANS.get(nn.split("-")[0])
    if p is None:
        raise SystemExit(f"no forced plan for {nn}")
    d = out_dir / "stage1"
    d.mkdir(exist_ok=True)
    (d / f"B{idx}.json").write_text(json.dumps({"nn": nn, "web": False, "forced": True, "plan": p, "log": []}, indent=1))
    mods = ", ".join(p["modules"]) or "none"
    text = f"Change: {p['change']}\nWhere: {p['location']}\nModules: {mods}\nWhy: {p['reason']}"
    return text, dict(stage1_ok=True, used_suggestion="forced", plan_location_ok=None, plan_modules=p["modules"])
 
 
sa.stage1 = forced_stage1
sys.argv = ["forced_alter"] + args
sa.main()
name = args[args.index("--name") + 1]
out = Path(args[args.index("--out") + 1]).expanduser() / name
meta = json.loads((out / "run_meta.json").read_text())
meta.update(experiment="exp3b-forced-plan", condition="forced", forced_plans=str(PLANS_PATH),
            forced_plans_md5=hashlib.md5(PLANS_PATH.read_bytes()).hexdigest())
(out / "run_meta.json").write_text(json.dumps(meta, indent=1))
print(f"[forced_alter] done -> {out}", flush=True)
