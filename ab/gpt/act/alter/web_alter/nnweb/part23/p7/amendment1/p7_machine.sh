#!/bin/bash
# P7 runner for one machine (protocol P7_protocol.md): two bands one after the other (4 rounds each, p7_round.sh), then
# one verification session: record + the best screened design of each band, 10 trainings each (p7_select.py); decision
# per band (p7_decide.py); if any band is accepted, P7c (fresh session, record + accepted, 10 each). Arm summaries
# (p7_arm_summary.py) written at the end. Log: counts and accepted bands only.
# Usage: .56: nohup bash ~/p7/p7_machine.sh L1 L3 > ~/p7/all_56.log 2>&1 < /dev/null &
#        .57: nohup bash ~/p7/p7_machine.sh L2 L4 > ~/p7/all_57.log 2>&1 < /dev/null &
set -u
X=~/p7; TOP=~/P7_ladder_1epoch; ACC=0.9681; DF=$(cat $X/dataframe_path.txt)
log() { echo "[$(date '+%F %T')] $*"; }
stop() { log "STOPPED: $*"; exit 1; }
[ "$(md5sum $X/record_97.py | cut -c1-8)" = "37e8bbd4" ] || stop "record md5"
S='{"lr": 0.01, "batch": 32, "momentum": 0.9, "dropout": 0.2, "transform": "norm_256_flip"}'
VER=$TOP/verify_$1_$2
[ -e $VER ] && stop "$VER exists"
for BAND in "$@"; do
  ROOT=$TOP/$BAND; E=$ROOT/g1; BAR=$E/bar
  [ -e $ROOT ] && stop "$ROOT exists"
  mkdir -p $BAR $ROOT/lib && echo $BAND > $ROOT/band.txt
  ( cd ~/nn-gpt && source .venv/bin/activate && python $X/p1_library.py $ROOT/lib ) || stop "library"
  cp $X/record_97.py $BAR/new_nn.py && cp $DF $BAR/dataframe.df && echo "$S" > $BAR/prm_override.json \
    && echo "P7 base = record" > $BAR/prm_source.txt && echo $ACC > $BAR/base_acc.txt && : > $BAR/refs.txt || stop "bar"
  log "P7 band $BAND start, base $(md5sum $BAR/new_nn.py | cut -c1-8), scripts $(cd $X && md5sum p7_gen.py p7_round.sh p7_machine.sh p7_select.py p7_decide.py | cut -c1-8 | tr '\n' ' ')"
  for R in 1 2 3 4; do
    bash $X/p7_round.sh $BAND $R > $E/round$R.log 2>&1 || stop "band $BAND round $R failed (see $E/round$R.log)"
    log "$BAND $(tail -1 $E/round$R.log | cut -c23-)"
  done
done
python3 $X/p7_select.py $VER $TOP/$1/g1/bar $TOP/$1 $TOP/$2 || stop "selection"
bash $X/p1_waitmem.sh || stop "GPU memory"
log "verification start"
( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $VER --epochs 1 --wait_gpu_mib 4000 \
    > $VER.log 2>&1 ) || stop "verification"
for t in 1 2 3; do  # Amendment 1: retry trainings lost to CUDA out-of-memory, never others
  oom=$(find $VER -name error.txt -exec grep -l "OutOfMemoryError" {} + 2>/dev/null | wc -l)
  [ "$oom" -eq 0 ] && break
  log "verification OOM retry $t: $oom trainings"
  for f in $(find $VER -name error.txt -exec grep -l "OutOfMemoryError" {} + 2>/dev/null); do mv $f $f.oom$t; done
  bash $X/p1_waitmem.sh || stop "GPU memory"
  ( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $VER --epochs 1 --wait_gpu_mib 4000 \
      >> $VER.log 2>&1 ) || stop "verification (retry $t)"
done
log "verification: $(find $VER -name eval_info.json | wc -l)/30 trained, $(find $VER -name error.txt | wc -l) errors"
dec=$(python3 $X/p7_decide.py $VER) || stop "decision"
log "accepted: $dec"
if [ "$dec" != "NONE" ]; then
  python3 $X/p7c_setup.py $VER/decision.json $TOP/P7c_$1_$2 $X/record_97.py $DF || stop "P7c setup"
  bash $X/p1_waitmem.sh || stop "GPU memory"
  log "P7c start (fresh session)"
  ( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $TOP/P7c_$1_$2 --epochs 1 --wait_gpu_mib 4000 \
      > $TOP/P7c_$1_$2.log 2>&1 ) || stop "P7c"
  python3 $X/p7_decide.py $TOP/P7c_$1_$2 > /dev/null || stop "P7c decision"
  log "P7c done"
fi
for BAND in "$@"; do
  python3 $X/p7_arm_summary.py $TOP/$BAND $X/record_97.py > $TOP/$BAND/arm_summary.txt 2>&1 || stop "summary $BAND"
done
log "P7 machine finished ($1 $2); summaries written once"
