#!/bin/bash
# E13 PILOT, round 4 (logged before it runs): arm cap with the parameter limit checked after the smoke test (a model
# above the limit fails like a code error and goes to the repair rounds). Dev set as before; writes
# ~/E13_pilot/generation_r4/cap. No GPU (smoke tests and parameter counts on the CPU); no training.
set -u
E=~/E13_pilot; S=~/e13; R=$E/generation_r4
URL=http://132.187.14.67:30005/v1; M=qwen38-27b
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAILED: $*"; exit 1; }
[ -e $R ] && fail "$R exists"
source ~/nn-gpt/.venv/bin/activate || fail "venv"
export CUDA_VISIBLE_DEVICES=""
curl -s -m 10 $URL/models | grep -q "\"$M\"" || fail "$M not served at $URL"
(cd $S && md5sum *.py *.sh > $E/scripts_r4.md5) && log "scripts hashed"
cd ~/nn-gpt-exp5 || fail "worktree"
log "generation r4: cap (enforced)"
PYTHONPATH=$HOME/nn-gpt-exp5 python $S/e13_gen.py --arm cap --set $E/set_dev.csv --target_epochs 1 --max_new_tokens 8192 \
  --workers 2 --vllm_url $URL --vllm_model $M --out $R --seed 13950 --samples 4 --name cap > $E/gen_r4_cap.log 2>&1 \
  || fail "cap (see $E/gen_r4_cap.log)"; grep "^\[exp5\] done" $E/gen_r4_cap.log
cd ~/nn-gpt && python $S/e13_classify.py $R/cap | tee $E/structure_r4.txt
python3 $S/pilot_inspect.py $R > $E/inspect_r4.txt; log "E13 PILOT ROUND 4 DONE (no training yet)"
