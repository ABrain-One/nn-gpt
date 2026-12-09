"""Exp 6: forced_alter.py (step 3b, unchanged) with one setting changed for plans that rewrite the model class.

Exp 3's stage 2 refuses an edit that adds or removes more than max(40, 30% of the file) lines and tells the LLM to make
"a few targeted changes, not a rewrite" (rule 7). That fits Exp 3, where the LLM chooses a small change, but it makes
the ResNet-18 plan of Exp 6 impossible: on 31 Oct every resnet18 job was refused in all 3 rounds (about 69 lines).
Here, for both Exp 6 plans: the limit is EDIT_BUDGET lines, and rule 7 asks to implement the plan completely.
Everything else (prompts, smoke test, repairs, seeds, sampling) is the step 3b code. Recorded in run_meta.json.
Usage: as forced_alter.py, e.g. (from ~/nn-gpt, venv active)
  python ~/thesis_evidence/forced_alter_exp6.py --plans ~/thesis_evidence/exp6_plans_stages.json --set ... --name gen_stages
"""
import hashlib
import json
import runpy
import sys
from pathlib import Path

EDIT_BUDGET = 150
OLD7 = "7. Keep the change small and focused: a few targeted changes (at most @BUDGET@ added or removed lines), not a rewrite."
NEW7 = ("7. Implement the planned change completely, even if it rewrites the model class (at most @BUDGET@ added or "
        "removed lines); change nothing that the plan does not ask for.")

sys.path.insert(0, str(Path.cwd()))
from ab.gpt.util.knowledge.exp2 import delta_alter as d2  # noqa: E402
from ab.gpt.util.knowledge.exp3 import edit_alter as ea  # noqa: E402

if ea.PROMPT.count(OLD7) != 1:
    sys.exit("[forced_alter_exp6] rule 7 not found in edit_alter.PROMPT -- code differs from the expected version")
ea.PROMPT = ea.PROMPT.replace(OLD7, NEW7)
_fill, _apply = d2.fill, d2.apply_edit


def fill(template, **kw):
    if "BUDGET" in kw:
        kw["BUDGET"] = EDIT_BUDGET
    return _fill(template, **kw)


def apply_edit(fmt, current, answer, budget):
    return _apply(fmt, current, answer, EDIT_BUDGET)


d2.fill, d2.apply_edit = fill, apply_edit
here = Path(__file__).resolve().parent
runpy.run_path(str(here / "forced_alter.py"), run_name="__main__")

args = sys.argv[1:]
out = Path(args[args.index("--out") + 1]).expanduser() / args[args.index("--name") + 1]
meta = json.loads((out / "run_meta.json").read_text())
meta.update(experiment="exp6-forced-plan", edit_budget=EDIT_BUDGET, rule7=NEW7,
            wrapper_md5=hashlib.md5(Path(__file__).read_bytes()).hexdigest())
(out / "run_meta.json").write_text(json.dumps(meta, indent=1))
print(f"[forced_alter_exp6] edit budget {EDIT_BUDGET}, rule 7 replaced -> {out}", flush=True)
