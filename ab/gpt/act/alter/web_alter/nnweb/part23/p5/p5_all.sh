#!/bin/bash
# P5 runner for one arm (protocol P5_protocol.md): 4 rounds (p5_round.sh), selection of the 2 best by screen + record,
# 10 trainings each (e18_select.py), e18_decide.py; if ACCEPTED, P5c (p5c_setup.py, fresh session). Report per arm
# (p5_report.py) printed once at the end. Log: counts and ACCEPTED / NOT ACCEPTED only.
# Usage (Amendment 1): forced on .56, plain on .57:
#   nohup bash ~/p5/p5_all.sh forced > ~/p5/all_forced.log 2>&1 < /dev/null &
set -u
ARM=$1; X=~/p5; ROOT=$(cat $X/root_$ARM.txt); E=$ROOT/g1; BAR=$E/bar; ACC=0.9681
DF=$(cat $X/dataframe_path.txt)
log() { echo "[$(date '+%F %T')] $*"; }
stop() { log "STOPPED: $*"; exit 1; }
[ "$(md5sum $X/record_97.py | cut -c1-8)" = "37e8bbd4" ] || stop "record md5"
[ -e $ROOT ] && stop "$ROOT exists"
mkdir -p $BAR $ROOT/lib
( cd ~/nn-gpt && source .venv/bin/activate && python $X/p1_library.py $ROOT/lib ) || stop "library"
cp $X/record_97.py $BAR/new_nn.py && cp $DF $BAR/dataframe.df \
  && echo '{"lr": 0.01, "batch": 32, "momentum": 0.9, "dropout": 0.2, "transform": "norm_256_flip"}' > $BAR/prm_override.json \
  && echo "P5 base = record" > $BAR/prm_source.txt && echo $ACC > $BAR/base_acc.txt && : > $BAR/refs.txt || stop "bar"
log "P5 start, arm $ARM, base $(md5sum $BAR/new_nn.py | cut -c1-8), scripts $(cd $X && md5sum p5_gen.py p5_sim.py p5_round.sh p5_all.sh | cut -c1-8 | tr '\n' ' ')"
for R in 1 2 3 4; do
  bash $X/p5_round.sh $ARM $R > $E/round$R.log 2>&1 || stop "round $R failed (see round$R.log)"
  log "$(tail -1 $E/round$R.log | cut -c23-)"
done
python3 $X/e18_select.py $E $BAR || stop "selection"
bash $X/p1_waitmem.sh || stop "GPU memory"
log "verification start"
( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $E/verify --epochs 1 --wait_gpu_mib 4000 \
    > $E/verify.log 2>&1 ) || stop "verification"
log "verification: $(find $E/verify -name eval_info.json | wc -l)/30 trained, $(find $E/verify -name error.txt | wc -l) errors"
dec=$(python3 $X/e18_decide.py $E) || stop "decision"
log "$dec"
if [ "$dec" = "ACCEPTED" ]; then
  python3 $X/p5c_setup.py $E/decision.json $ROOT/P5c $X/record_97.py $DF || stop "P5c setup"
  bash $X/p1_waitmem.sh || stop "GPU memory"
  log "P5c start (fresh session)"
  ( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $ROOT/P5c --epochs 1 --wait_gpu_mib 4000 \
      > $ROOT/P5c.log 2>&1 ) || stop "P5c"
  log "P5c: $(find $ROOT/P5c -name eval_info.json | wc -l)/20 trained, $(find $ROOT/P5c -name error.txt | wc -l) errors"
fi
python3 $X/p5_report.py $ROOT > $ROOT/report.txt 2>&1 || stop "report"
log "P5 $ARM finished; report written once (report.txt)"
log "chain-of-thought probe start (3 proposals, thinking on, no training)"
bash $X/p5_cot.sh $ARM > $ROOT/cot_probe.log 2>&1
log "chain-of-thought probe: $(tail -3 $ROOT/cot_probe.log | tr '\n' ' ')"
