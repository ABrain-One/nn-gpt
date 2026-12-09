#!/bin/bash
# P2 runner on .57 (protocol P2_protocol.md): one generation of the pretrained designer with the training fixed to the
# record's. 4 rounds of 10 proposals (p2_round.sh), screening, best 2 + record verified 10x each (e18_select.py),
# e18_decide.py; if ACCEPTED, the fresh-session confirmation P2c (p2c_setup.py, 10 + 10 trainings) and p2_report.py.
# Log: counts and ACCEPTED / NOT ACCEPTED only.
# Usage: nohup bash ~/p2/p2_all.sh 0.9681 > ~/P2_qwen38_pretrained-architecture_training-fixed_1epoch/all.log 2>&1 < /dev/null &
#   0.9681 = the P0 mean (record retrained 10x on .57) / 100, fixed in the protocol
set -u
ACC=$1
ROOT=~/P2_qwen38_pretrained-architecture_training-fixed_1epoch; E=$ROOT/g1; BAR=$E/bar; X=~/p2; P1=~/p1
DF=~/E14_gate1_record-vs-top5_1epoch/record/synth_nn/B0/dataframe.df
log() { echo "[$(date '+%F %T')] $*"; }
stop() { log "STOPPED: $*"; exit 1; }
[ "$ACC" = "0.9681" ] || stop "BASE_ACC must be 0.9681 (protocol)"
[ "$(md5sum ~/p0/record_97.py | cut -c1-8)" = "37e8bbd4" ] || stop "record md5"
[ -e $E ] && stop "g1 exists"
mkdir -p $BAR $ROOT/lib
( cd ~/nn-gpt && source .venv/bin/activate && python $P1/p1_library.py $ROOT/lib ) || stop "library"
cp ~/p0/record_97.py $BAR/new_nn.py && cp $DF $BAR/dataframe.df \
  && echo '{"lr": 0.01, "batch": 32, "momentum": 0.9, "dropout": 0.2, "transform": "norm_256_flip"}' > $BAR/prm_override.json \
  && echo "P2 base = record" > $BAR/prm_source.txt && echo $ACC > $BAR/base_acc.txt && : > $BAR/refs.txt || stop "bar"
log "P2 start, base $(md5sum $BAR/new_nn.py | cut -c1-8), settings $(cat $BAR/prm_override.json)"
for R in 1 2 3 4; do
  bash $X/p2_round.sh $R > $E/round$R.log 2>&1 || stop "round $R failed (see round$R.log)"
  log "$(tail -1 $E/round$R.log | cut -c23-)"
done
python3 $P1/e18_select.py $E $BAR || stop "selection"
bash $P1/p1_waitmem.sh || stop "GPU memory"
log "verification start"
( cd ~/nn-gpt && source .venv/bin/activate && python /home/shah/e13/retrain_exp_e14.py --out $E/verify --epochs 1 --wait_gpu_mib 4000 \
    > $E/verify.log 2>&1 ) || stop "verification"
log "verification: $(find $E/verify -name eval_info.json | wc -l)/30 trained, $(find $E/verify -name error.txt | wc -l) errors"
dec=$(python3 $P1/e18_decide.py $E) || stop "decision"
log "$dec"
if [ "$dec" = "ACCEPTED" ]; then
  python3 $X/p2c_setup.py $E/decision.json $ROOT/P2c || stop "P2c setup"
  bash $P1/p1_waitmem.sh || stop "GPU memory"
  log "P2c start (fresh session)"
  ( cd ~/nn-gpt && source .venv/bin/activate && python /home/shah/e13/retrain_exp_e14.py --out $ROOT/P2c --epochs 1 --wait_gpu_mib 4000 \
      > $ROOT/P2c.log 2>&1 ) || stop "P2c"
  log "P2c: $(find $ROOT/P2c -name eval_info.json | wc -l)/20 trained, $(find $ROOT/P2c -name error.txt | wc -l) errors"
fi
python3 $X/p2_report.py $ROOT > $ROOT/report.txt 2>&1 || stop "report"
log "P2 finished; report written once (report.txt)"
