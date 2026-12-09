#!/bin/bash
# E13 PILOT, generation round 2 (prompt tuned after round 1; see the log). Reuses ~/E13_pilot's dev set, pool and notes;
# writes ~/E13_pilot/generation_r2 (round 1 stays in ~/E13_pilot/generation). No GPU; smoke tests on the CPU.
set -u
E=~/E13_pilot; S=~/e13; R=$E/generation_r2
URL=http://132.187.14.67:30005/v1; M=qwen38-27b
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAILED: $*"; exit 1; }
[ -e $R ] && fail "$R exists"
source ~/nn-gpt/.venv/bin/activate || fail "venv"
export CUDA_VISIBLE_DEVICES=""
curl -s -m 10 $URL/models | grep -q "\"$M\"" || fail "$M not served at $URL"
(cd $S && md5sum *.py *.sh > $E/scripts_r2.md5) && log "scripts hashed"
cd ~/nn-gpt-exp5 || fail "worktree"
G="--set $E/set_dev.csv --target_epochs 1 --max_new_tokens 8192 --workers 2 --vllm_url $URL --vllm_model $M --out $R"
log "generation r2: own"
PYTHONPATH=$HOME/nn-gpt-exp5 python $S/e13_gen.py --arm own $G --seed 13500 --samples 4 --name own > $E/gen_r2_own.log 2>&1 \
  || fail "own (see $E/gen_r2_own.log)"; grep "^\[exp5\] done" $E/gen_r2_own.log
for r in 1 2 3 4; do
  log "generation r2: web$r"
  PYTHONPATH=$HOME/nn-gpt-exp5 python $S/e13_gen.py --arm web $G --seed $((13600 + 10 * r)) --samples 1 \
    --extra_info $E/notes/w$r.json --name web$r > $E/gen_r2_web$r.log 2>&1 || fail "web$r (see $E/gen_r2_web$r.log)"
  grep "^\[exp5\] done" $E/gen_r2_web$r.log
done
log "generation r2: small (E10 prompt, unchanged)"
PYTHONPATH=$HOME/nn-gpt-exp5 python $S/e13_gen.py --arm small $G --seed 13700 --samples 2 --name small > $E/gen_r2_small.log 2>&1 \
  || fail "small (see $E/gen_r2_small.log)"; grep "^\[exp5\] done" $E/gen_r2_small.log
log "structure and size"
cd ~/nn-gpt && python $S/e13_classify.py $R/own $R/web1 $R/web2 $R/web3 $R/web4 $R/small | tee $E/structure_r2.txt
log "E13 PILOT ROUND 2 DONE (no training yet)"
