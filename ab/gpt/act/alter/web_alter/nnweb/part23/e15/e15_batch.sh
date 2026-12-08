#!/bin/bash
# E15 one batch (B = 1, 2 or 3), on .56: s3 parents (B > 1) -> generate s0..s3 (10 each, cluster LLM, smoke tests on the
# local GPU) -> settings (e15_prm.py) -> one interleaved screening session (record + s0..s3, 1 epoch each).
# Usage: nohup bash ~/e15/e15_batch.sh B > ~/E15_qwen38_designer-prompts_vs-record_1epoch/batchB.log 2>&1 < /dev/null &
set -u
B=$1; E=~/E15_qwen38_designer-prompts_vs-record_1epoch; S=~/e15
URL=http://132.187.14.67:30005/v1; M=qwen38-27b
REC=~/E14_gate1A_record-vs-top5-same-recipe_1epoch/record/synth_nn/B0
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAIL: $*"; exit 1; }
[ -e $E/screen/b$B ] && fail "batch $B exists"
mkdir -p $E/gen $E/screen
curl -s -m 10 $URL/models | grep -q "\"$M\"" || fail "$M not served at $URL"
source ~/nn-gpt/.venv/bin/activate
if [ "$B" -gt 1 ]; then
  prev=""; for i in $(seq 1 $((B - 1))); do prev="$prev $E/screen/b$i"; done
  python3 $S/e15_parents.py $E/parents_b$B.json $prev || fail "parents"
  python3 $S/e15_library.py $S/dataset_code_epoch1.jsonl $E/lib_b$B $E/parents_b$B.json || fail "library b$B"
  X3=$E/lib_b$B/extra_library_parents.json
else
  X3=$S/lib/extra_library.json
fi
cd ~/nn-gpt-exp5 && export PYTHONPATH=~/nn-gpt-exp5
for a in s0 s1 s2 s3; do
  case $a in
    s0) base=15000; X="" ;;
    s1) base=16000; X="--extra_info $S/lib/extra_library.json" ;;
    s2) base=17000; X="--extra_info $S/lib/extra_library.json" ;;
    s3) base=18000; X="--extra_info $X3" ;;
  esac
  seed=$((base + 100 * B))
  log "generate $a batch $B (seed $seed)"
  python $S/e15_gen.py --arm $a --sigs $S/dataset_sigs.npz --set $S/lib/set_record.csv $X --target_epochs 1 \
    --max_new_tokens 8192 --workers 2 --vllm_url $URL --vllm_model $M --samples 10 --seed $seed \
    --out $E/gen --name b${B}_$a > $E/gen/b${B}_$a.log 2>&1 || fail "generation $a (see $E/gen/b${B}_$a.log)"
  grep "^\[exp5\] done" $E/gen/b${B}_$a.log
  python3 $S/e15_prm.py $E/gen/b${B}_$a $a || fail "settings $a"
done
python3 $S/e15_screen_setup.py $E/screen/b$B $REC $E/gen/b${B}_s0 $E/gen/b${B}_s1 $E/gen/b${B}_s2 $E/gen/b${B}_s3 \
  || fail "screen setup"
log "screen batch $B"
cd ~/nn-gpt && python /home/shah/e13/retrain_exp_e14.py --out $E/screen/b$B --epochs 1 > $E/screen/b$B.log 2>&1 \
  || fail "screen training"
log "batch $B done: $(find $E/screen/b$B -name eval_info.json | wc -l) trained, $(find $E/screen/b$B -name error.txt | wc -l) errors"
