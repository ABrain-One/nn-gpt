#!/bin/bash
# E13 PILOT on the dev networks (prompt tuning only, never evidence). No GPU: smoke tests on the CPU; no training.
# Steps: dev set -> web pool -> web notes -> generation (own 4, web 4 = 4 runs x 1, small 2 per network) -> structure.
# Own folder ~/E13_pilot; stops at the first error. Run from anywhere on .57: bash ~/e13/run_pilot.sh
set -u
E=~/E13_pilot; S=~/e13
URL=http://132.187.14.67:30005/v1; M=qwen38-27b
SCH=${SCH_URL:-http://localhost:8007}   # sch runs locally on .57 (start_sch.sh); the cluster sch is gone
SET27=~/E9_qwen36_find-and-verify_noweb_27nets/generation/set_exp7.csv
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAILED: $*"; exit 1; }
[ -e $E ] && fail "$E exists"
mkdir -p $E
source ~/nn-gpt/.venv/bin/activate || fail "venv"
export CUDA_VISIBLE_DEVICES=""
curl -s -m 10 $URL/models | grep -q "\"$M\"" || fail "$M not served at $URL"
curl -s -m 180 -H "Content-Type: application/json" -d '{"q":"CIFAR-10 ResNet-9","n":1,"with_html":false,"lang":"en"}' $SCH/sch | grep -q items || fail "sch not answering at $SCH (bash ~/e13/start_sch.sh)"
(cd $S && md5sum *.py *.sh > $E/scripts.md5) && log "scripts: $(wc -l < $E/scripts.md5) files hashed"
log "1/5 dev set"
(cd ~/nn-gpt && PYTHONPATH=$HOME/nn-gpt python $S/e13_devset.py $SET27 $E 5) || fail "dev set"
log "2/5 web pool (shared by all networks)"
python $S/e13_pool.py --out $E/pool --vllm_url $URL --vllm_model $M --sch_url $SCH > $E/pool.log 2>&1 || fail "pool (see $E/pool.log)"
tail -n 1 $E/pool.log
log "3/5 web notes (4 runs)"
python $S/e13_notes.py $E/pool/pool.json $E/set_dev.csv $E/notes 4 || fail "notes"
log "4/5 generation (2 parallel requests, 1 epoch target, smoke tests on the CPU)"
cd ~/nn-gpt-exp5 || fail "worktree"
G="--set $E/set_dev.csv --target_epochs 1 --max_new_tokens 8192 --workers 2 --vllm_url $URL --vllm_model $M --out $E/generation"
PYTHONPATH=$HOME/nn-gpt-exp5 python $S/e13_gen.py --arm own $G --seed 13500 --samples 4 --name own > $E/gen_own.log 2>&1 \
  || fail "own (see $E/gen_own.log)"; grep "^\[exp5\] done" $E/gen_own.log
for r in 1 2 3 4; do
  PYTHONPATH=$HOME/nn-gpt-exp5 python $S/e13_gen.py --arm web $G --seed $((13600 + 10 * r)) --samples 1 \
    --extra_info $E/notes/w$r.json --name web$r > $E/gen_web$r.log 2>&1 || fail "web$r (see $E/gen_web$r.log)"
  grep "^\[exp5\] done" $E/gen_web$r.log
done
PYTHONPATH=$HOME/nn-gpt-exp5 python $S/e13_gen.py --arm small $G --seed 13700 --samples 2 --name small > $E/gen_small.log 2>&1 \
  || fail "small (see $E/gen_small.log)"; grep "^\[exp5\] done" $E/gen_small.log
log "5/5 structure and size"
cd ~/nn-gpt && python $S/e13_classify.py $E/generation/own $E/generation/web1 $E/generation/web2 $E/generation/web3 \
  $E/generation/web4 $E/generation/small | tee $E/structure.txt
log "E13 PILOT GENERATION DONE (no training yet)"
