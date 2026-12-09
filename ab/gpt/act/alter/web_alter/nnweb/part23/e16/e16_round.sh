#!/bin/bash
# E16 one round (R = 1..4), on .56: S3 of E15 continued. Parents = the 3 best S3 designs screened so far (E15 batches
# 1-3 and E16 rounds < R) -> generate 10 S3 proposals (e15_gen.py --arm s3, unchanged) -> settings -> one screening
# session (record + the proposals that passed their checks).
# Usage: nohup bash ~/e16/e16_round.sh R > ~/E16_qwen38_s3-feedback-continued_vs-record_1epoch/roundR.log 2>&1 < /dev/null &
set -u
R=$1; E=~/E16_qwen38_s3-feedback-continued_vs-record_1epoch; E15=~/E15_qwen38_designer-prompts_vs-record_1epoch
S=~/e15; URL=http://132.187.14.67:30005/v1; M=qwen38-27b
REC=~/E14_gate1A_record-vs-top5-same-recipe_1epoch/record/synth_nn/B0
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAIL: $*"; exit 1; }
[ -e $E/screen/r$R ] && fail "round $R exists"
mkdir -p $E/gen $E/screen $E/empty/synth_nn
curl -s -m 10 $URL/models | grep -q "\"$M\"" || fail "$M not served at $URL"
source ~/nn-gpt/.venv/bin/activate
prev="$E15/screen/b1 $E15/screen/b2 $E15/screen/b3"
for i in $(seq 1 $((R - 1))); do prev="$prev $E/screen/r$i"; done
python3 $S/e15_parents.py $E/parents_r$R.json $prev > /dev/null || fail "parents"
python3 $S/e15_library.py $S/dataset_code_epoch1.jsonl $E/lib_r$R $E/parents_r$R.json > /dev/null || fail "library"
seed=$((19000 + 100 * R))
log "generate s3 round $R (seed $seed)"
cd ~/nn-gpt-exp5 && export PYTHONPATH=~/nn-gpt-exp5
python $S/e15_gen.py --arm s3 --sigs $S/dataset_sigs.npz --set $S/lib/set_record.csv \
  --extra_info $E/lib_r$R/extra_library_parents.json --target_epochs 1 --max_new_tokens 8192 --workers 2 \
  --vllm_url $URL --vllm_model $M --samples 10 --seed $seed --out $E/gen --name r${R}_s3 > $E/gen/r${R}_s3.log 2>&1 \
  || fail "generation (see $E/gen/r${R}_s3.log)"
grep "^\[exp5\] done" $E/gen/r${R}_s3.log
python3 $S/e15_prm.py $E/gen/r${R}_s3 s3 || fail "settings"
python3 $S/e15_screen_setup.py $E/screen/r$R $REC $E/empty $E/empty $E/empty $E/gen/r${R}_s3 || fail "screen setup"
log "screen round $R"
cd ~/nn-gpt && python /home/shah/e13/retrain_exp_e14.py --out $E/screen/r$R --epochs 1 > $E/screen/r$R.log 2>&1 \
  || fail "screen training"
log "round $R done: $(find $E/screen/r$R -name eval_info.json | wc -l) trained, $(find $E/screen/r$R -name error.txt | wc -l) errors"
