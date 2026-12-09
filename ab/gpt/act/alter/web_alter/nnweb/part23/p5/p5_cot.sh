#!/bin/bash
# P5 chain-of-thought probe (Amendment 1), after an arm has finished: 3 proposals of the arm's prompt with Qwen thinking
# ON (up to 24,000 output tokens; reasoning saved even if cut off), seeds 69901-69903, NO checks used, NO training.
# Usage: bash ~/p5/p5_cot.sh ARM   (called at the end of p5_all.sh)
set -u
ARM=$1; X=~/p5; ROOT=$(cat $X/root_$ARM.txt); O=$ROOT/cot_probe
[ -e $O ] && { echo "$O exists"; exit 1; }
mkdir -p $O
source ~/nn-gpt/.venv/bin/activate
cd ~/nn-gpt-exp5 && export PYTHONPATH=~/nn-gpt-exp5
timeout 10800 python $X/p5_gen.py --arm $ARM --think 1 --sigs ~/e15/dataset_sigs.npz --base $X/record_97.py --base_acc 0.9681 \
  --refs /dev/null --set $ROOT/lib/set_p1.csv --extra_info $ROOT/lib/extra_library.json --target_epochs 1 \
  --max_new_tokens 24000 --max_repairs 0 --workers 1 --vllm_url http://132.187.14.67:30005/v1 --vllm_model qwen38-27b \
  --samples 3 --seed 69901 --out $O --name probe > $O/probe.log 2>&1
python3 - $O/probe <<'PY'
import json, sys
from pathlib import Path
for d in sorted(Path(sys.argv[1]).glob("*/B*")):
    t = json.loads((d / "transcript.json").read_text())
    (d.parent.parent / f"cot_{d.name}.txt").write_text(t[0]["reasoning"] if t else "")
    print(f"probe {d.name}: reasoning {len(t[0]['reasoning']) if t else 0} chars, finish {t[0]['finish'] if t else None}")
PY
