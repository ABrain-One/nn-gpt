#!/bin/bash
# E16 runner on .56: rounds 1-4 (e16_round.sh), then selection (e16_select.py), then verification (retrain_exp_e14.py).
# Stops at the first failure. Prints counts only. Usage:
#   nohup bash ~/e16/e16_all.sh > ~/E16_qwen38_s3-feedback-continued_vs-record_1epoch/all.log 2>&1 < /dev/null &
set -u
E=~/E16_qwen38_s3-feedback-continued_vs-record_1epoch; E15=~/E15_qwen38_designer-prompts_vs-record_1epoch
REC=~/E14_gate1A_record-vs-top5-same-recipe_1epoch/record/synth_nn/B0
log() { echo "[$(date '+%F %T')] $*"; }
mkdir -p $E
for R in 1 2 3 4; do
  log "round $R start"
  bash ~/e16/e16_round.sh $R > $E/round$R.log 2>&1 || { log "STOPPED: round $R failed (see round$R.log)"; exit 1; }
  log "$(tail -1 $E/round$R.log | cut -c23-)"
done
python3 ~/e16/e16_select.py $E $E15 $REC || { log "STOPPED: selection failed"; exit 1; }
log "verification start"
cd ~/nn-gpt && source .venv/bin/activate && python /home/shah/e13/retrain_exp_e14.py --out $E/verify --epochs 1 \
  > $E/verify.log 2>&1 || { log "STOPPED: verification failed"; exit 1; }
log "verification finished: $(find $E/verify -name eval_info.json | wc -l)/40 trained, $(find $E/verify -name error.txt | wc -l) errors"
