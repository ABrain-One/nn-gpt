#!/bin/bash
# P9 runner for one machine (protocol P9_protocol.md) = p7_machine.sh (5bea2e7c) for arms C/S: donor pool (p9_pool.py,
# once per machine), the given arms one after the other (4 rounds each, p9_round.sh), then one verification session:
# record + the best screened design of each arm, 10 each (p7_select.py); p7_decide.py; P9c (fresh session) for accepted
# arms; summaries (p7b_arm_summary.py: summary_1to8.json over the rounds that exist). OOM retries as P7.
# Usage: nohup bash ~/p9/p9_machine.sh C S > ~/p9/all.log 2>&1 < /dev/null &   (or one arm per machine)
set -u
X=~/p9; TOP=~/P9_combine_1epoch; ACC=0.9681; DF=$(cat $X/dataframe_path.txt)
log() { echo "[$(date '+%F %T')] $*"; }
stop() { log "STOPPED: $*"; exit 1; }
[ "$(md5sum $X/record_97.py | cut -c1-8)" = "37e8bbd4" ] || stop "record md5"
S='{"lr": 0.01, "batch": 32, "momentum": 0.9, "dropout": 0.2, "transform": "norm_256_flip"}'
TAG=$(echo "$@" | tr ' ' '_'); VER=$TOP/verify_$TAG
[ -e $VER ] && stop "$VER exists"
mkdir -p $TOP
if [ ! -f $TOP/pool.json ]; then
  ( cd ~/nn-gpt && source .venv/bin/activate && python $X/p9_pool.py $TOP/pool.json ) > $TOP/pool.log 2>&1 || stop "pool"
fi
log "pool $(md5sum $TOP/pool.json | cut -c1-8): $(head -1 $TOP/pool.log)"
for ARM in "$@"; do
  ROOT=$TOP/$ARM; E=$ROOT/g1; BAR=$E/bar
  [ -e $ROOT ] && stop "$ROOT exists"
  mkdir -p $BAR $ROOT/lib && echo $ARM > $ROOT/band.txt
  ( cd ~/nn-gpt && source .venv/bin/activate && python $X/p1_library.py $ROOT/lib ) || stop "library"
  cp $X/record_97.py $BAR/new_nn.py && cp $DF $BAR/dataframe.df && echo "$S" > $BAR/prm_override.json \
    && echo "P9 base = record" > $BAR/prm_source.txt && echo $ACC > $BAR/base_acc.txt && : > $BAR/refs.txt || stop "bar"
  log "P9 arm $ARM start, base $(md5sum $BAR/new_nn.py | cut -c1-8), scripts $(cd $X && md5sum p9_gen.py p9_round.sh p9_machine.sh p9_pool.py | cut -c1-8 | tr '\n' ' ')"
  for R in 1 2 3 4; do
    bash $X/p9_round.sh $ARM $R > $E/round$R.log 2>&1 || stop "arm $ARM round $R failed (see $E/round$R.log)"
    log "$ARM $(tail -1 $E/round$R.log | cut -c23-)"
  done
done
ARMS=""; for ARM in "$@"; do ARMS="$ARMS $TOP/$ARM"; done
python3 $X/p7_select.py $VER $TOP/$1/g1/bar $ARMS || stop "selection"
bash $X/p1_waitmem.sh || stop "GPU memory"
log "verification start"
( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $VER --epochs 1 --wait_gpu_mib 4000 \
    > $VER.log 2>&1 ) || stop "verification"
for t in 1 2 3; do
  oom=$(find $VER -name error.txt -exec grep -l "OutOfMemoryError" {} + 2>/dev/null | wc -l)
  [ "$oom" -eq 0 ] && break
  log "verification OOM retry $t: $oom trainings"
  for f in $(find $VER -name error.txt -exec grep -l "OutOfMemoryError" {} + 2>/dev/null); do mv $f $f.oom$t; done
  bash $X/p1_waitmem.sh || stop "GPU memory"
  ( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $VER --epochs 1 --wait_gpu_mib 4000 \
      >> $VER.log 2>&1 ) || stop "verification (retry $t)"
done
log "verification: $(find $VER -name eval_info.json | wc -l) trained, $(find $VER -name error.txt | wc -l) errors"
dec=$(python3 $X/p7_decide.py $VER) || stop "decision"
log "accepted: $dec"
if [ "$dec" != "NONE" ]; then
  C=$TOP/P9c_$TAG
  python3 $X/p7c_setup.py $VER/decision.json $C $X/record_97.py $DF || stop "P9c setup"
  bash $X/p1_waitmem.sh || stop "GPU memory"
  log "P9c start (fresh session)"
  ( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $C --epochs 1 --wait_gpu_mib 4000 > $C.log 2>&1 ) || stop "P9c"
  python3 $X/p7_decide.py $C > /dev/null || stop "P9c decision"
  log "P9c done"
fi
for ARM in "$@"; do
  python3 $X/p7b_arm_summary.py $TOP/$ARM $X/record_97.py > $TOP/$ARM/arm_summary.txt 2>&1 || stop "summary $ARM"
done
log "P9 machine finished ($*); summaries written once"
