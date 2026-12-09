#!/bin/bash
# E11 (Qwen3.8 . forced block . web vs own knowledge vs original . 10 networks), pre-registered 4 Nov before any
# generation. Inputs, generation (LLM on the DGX, smoke tests on the CPU, so E10 keeps the GPU), lock, originals,
# then waits for E10 to finish and trains web, own and originals for 2 epochs, interleaved, in one session on .57.
# Own folder; touches nothing else. Stops at the first error.
set -u
E=~/E11_qwen38_forced-block_web-vs-own-vs-original_10nets
URL=http://132.187.14.67:30038/v1; M=qwen3.8-27b
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAILED: $*"; exit 1; }
manifest() { (cd $E && find "$1" -type f | sort | xargs md5sum > $E/manifest_$2.md5) && log "manifest $2: $(wc -l < $E/manifest_$2.md5) files"; }
for d in $E/inputs $E/generation $E/originals $E/training; do [ -e $d ] && fail "$d exists"; done
source ~/nn-gpt/.venv/bin/activate || fail "venv"
curl -s -m 10 $URL/models | grep -q "\"$M\"" || fail "$M not served at $URL"

log "1/6 inputs"
cd ~/nn-gpt && PYTHONPATH=$HOME/nn-gpt CUDA_VISIBLE_DEVICES="" python ~/thesis_evidence/e11_prepare.py $E/inputs || fail "inputs"

log "2/6 generation (seed 11000, 5 models per network, smoke tests on the CPU)"
cd ~/nn-gpt-exp5 || fail "worktree"
for arm in web own; do
  ONLY=$(python3 -c "import json; print(','.join(json.load(open('$E/inputs/${arm}_blocks.json'))))")
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=$HOME/nn-gpt-exp5 python ~/thesis_evidence/e11_forced.py --set $E/inputs/set_e11.csv \
    --seed 11000 --samples 5 --vllm_url $URL --vllm_model $M --extra_info $E/inputs/${arm}_blocks.json --only "$ONLY" \
    --out $E/generation --name $arm > $E/generation_$arm.log 2>&1 || fail "generation $arm (see $E/generation_$arm.log)"
  grep "^\[exp5\] done" $E/generation_$arm.log
done

log "3/6 lock generation, build originals"
chmod -R a-w $E/generation $E/inputs && manifest generation generation
python ~/thesis_evidence/make_originals.py $E/generation/web $E/originals || fail "make_originals"

log "4/6 wait for E10 (Exp 8) to finish (its training uses the GPU)"
until grep -q "EXP 8 DONE\|FAILED" ~/exp8_train57.log 2>/dev/null; do sleep 600; done
grep -q "EXP 8 DONE" ~/exp8_train57.log || fail "E10 failed; E11 training not started"

log "5/6 training (2 epochs, interleaved: web, own, originals)"
cd ~/nn-gpt || fail "nn-gpt"
python ~/thesis_evidence/retrain_exp.py --out $E/training --epochs 2 --run web=$E/generation/web \
  --run own=$E/generation/own --originals $E/originals > $E/training.log 2>&1 || fail "training (see $E/training.log)"
tail -n 1 $E/training.log
chmod -R a-w $E/training && manifest training training
log "6/6 E11 TRAINING DONE"
