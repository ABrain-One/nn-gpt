#!/bin/bash
# E13 PILOT, round 3 (logged before it runs): arm force (one ranked web architecture per run, implemented exactly)
# and arm cap (free replacement with a parameter limit). Reuses ~/E13_pilot's dev set and pool; writes
# ~/E13_pilot/ranked and ~/E13_pilot/generation_r3. No GPU; smoke tests on the CPU; no training.
set -u
E=~/E13_pilot; S=~/e13; R=$E/generation_r3
URL=http://132.187.14.67:30005/v1; M=qwen38-27b
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAILED: $*"; exit 1; }
[ -e $R ] && fail "$R exists"
source ~/nn-gpt/.venv/bin/activate || fail "venv"
export CUDA_VISIBLE_DEVICES=""
curl -s -m 10 $URL/models | grep -q "\"$M\"" || fail "$M not served at $URL"
(cd $S && md5sum *.py *.sh > $E/scripts_r3.md5) && log "scripts hashed"
log "rank the pool (top 4 by the reported CIFAR-10 result)"
python $S/e13_rank.py $E/pool/pool.json $E/set_dev.csv $E/ranked 4 || fail "rank"
cd ~/nn-gpt-exp5 || fail "worktree"
G="--set $E/set_dev.csv --target_epochs 1 --max_new_tokens 8192 --workers 2 --vllm_url $URL --vllm_model $M --out $R"
for k in 1 2 3 4; do
  log "generation r3: force f$k"
  PYTHONPATH=$HOME/nn-gpt-exp5 python $S/e13_gen.py --arm force $G --seed $((13800 + 10 * k)) --samples 1 \
    --extra_info $E/ranked/f$k.json --name force$k > $E/gen_r3_force$k.log 2>&1 || fail "force$k (see $E/gen_r3_force$k.log)"
  grep "^\[exp5\] done" $E/gen_r3_force$k.log
done
log "generation r3: cap"
PYTHONPATH=$HOME/nn-gpt-exp5 python $S/e13_gen.py --arm cap $G --seed 13900 --samples 4 --name cap > $E/gen_r3_cap.log 2>&1 \
  || fail "cap (see $E/gen_r3_cap.log)"; grep "^\[exp5\] done" $E/gen_r3_cap.log
log "structure and size"
cd ~/nn-gpt && python $S/e13_classify.py $R/force1 $R/force2 $R/force3 $R/force4 $R/cap | tee $E/structure_r3.txt
python3 $S/pilot_inspect.py $R > $E/inspect_r3.txt; log "E13 PILOT ROUND 3 DONE (no training yet)"
