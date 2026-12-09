#!/bin/bash
# E17 runner on .56: bar folder (E16b model C, fixed training), rounds 1-4, selection, verification. Counts only.
# Usage: nohup bash ~/e17/e17_all.sh > ~/E17_qwen38_architecture-only_fixed-recipe_vs-C_1epoch/all.log 2>&1 < /dev/null &
set -u
E=~/E17_qwen38_architecture-only_fixed-recipe_vs-C_1epoch; BAR=$E/bar
REC=~/E14_gate1A_record-vs-top5-same-recipe_1epoch/record/synth_nn/B0
log() { echo "[$(date '+%F %T')] $*"; }
mkdir -p $BAR
if [ ! -f $BAR/new_nn.py ]; then
  cp ~/e16b/models/rec_arch__e16_train.py $BAR/new_nn.py && cp $REC/dataframe.df $BAR/dataframe.df \
    && echo '{"lr": 0.002, "batch": 128, "momentum": 0.75, "transform": "norm_32_flip"}' > $BAR/prm_override.json \
    && echo "fixed: E17 bar" > $BAR/prm_source.txt || { log "STOPPED: bar folder"; exit 1; }
fi
[ "$(md5sum $BAR/new_nn.py | cut -c1-8)" = "b5de218f" ] || { log "STOPPED: bar md5"; exit 1; }
log "bar ok (b5de218f)"
for R in 1 2 3 4; do
  log "round $R start"
  bash ~/e17/e17_round.sh $R > $E/round$R.log 2>&1 || { log "STOPPED: round $R failed (see round$R.log)"; exit 1; }
  log "$(tail -1 $E/round$R.log | cut -c23-)"
done
python3 ~/e17/e17_select.py $E $BAR || { log "STOPPED: selection failed"; exit 1; }
log "verification start"
cd ~/nn-gpt && source .venv/bin/activate && python /home/shah/e13/retrain_exp_e14.py --out $E/verify --epochs 1 \
  > $E/verify.log 2>&1 || { log "STOPPED: verification failed"; exit 1; }
log "verification finished: $(find $E/verify -name eval_info.json | wc -l)/30 trained, $(find $E/verify -name error.txt | wc -l) errors"
