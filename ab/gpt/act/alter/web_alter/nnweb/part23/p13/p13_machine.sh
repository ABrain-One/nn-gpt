#!/bin/bash
# P13 runner (protocol P13_protocol.md) = p12_machine.sh (a0b3cf9a) with base_p13.py (record + one-epoch recipe, general
# train_setup; 97.07% mean of 35), arms W (weakness analysis in the prompt) and N (same prompt without it):
# the given arms one after the other (4 rounds each, p13_round.sh), then one verification session: base + the best
# screened design of each arm, 10 each (p7_select.py); p7_decide.py (each arm vs the base, Welch 95%); P13c (fresh
# session: base + accepted designs, 10 each) for accepted arms; summaries (p7b_arm_summary.py against the base);
# W - N comparison (p13_compare.py). Waits until P12 has ended on this machine.
# Usage: nohup bash ~/p13/p13_machine.sh W N > ~/p13/all.log 2>&1 < /dev/null &
set -u
X=~/p13; TOP=~/P13_weakness-prompt_1epoch; ACC=0.9707; DF=$(cat $X/dataframe_path.txt); BASE=$X/base_p13.py
log() { echo "[$(date '+%F %T')] $*"; }
stop() { log "STOPPED: $*"; exit 1; }
[ "$(md5sum $BASE | cut -c1-8)" = "a4cd92b8" ] || stop "base md5"
while pgrep -f "^bash /home/shah/p12/p12_machine.sh" > /dev/null; do sleep 300; done  # P12 first (one GPU)
log "P12 not running; P13 starts"
S='{"lr": 0.01, "batch": 32, "momentum": 0.9, "dropout": 0.2, "transform": "norm_256_flip"}'
TAG=$(echo "$@" | tr ' ' '_'); VER=$TOP/verify_$TAG
[ -e $VER ] && stop "$VER exists"
mkdir -p $TOP
for ARM in "$@"; do
  ROOT=$TOP/$ARM; E=$ROOT/g1; BAR=$E/bar
  [ -e $ROOT ] && stop "$ROOT exists"
  mkdir -p $BAR $ROOT/lib && echo $ARM > $ROOT/band.txt
  ( cd ~/nn-gpt && source .venv/bin/activate && python $X/p1_library.py $ROOT/lib ) || stop "library"
  cp $BASE $BAR/new_nn.py && cp $DF $BAR/dataframe.df && echo "$S" > $BAR/prm_override.json \
    && echo "P13 base = record + recipe (P4 B, general train_setup)" > $BAR/prm_source.txt && echo $ACC > $BAR/base_acc.txt && : > $BAR/refs.txt || stop "bar"
  log "P13 arm $ARM start, base $(md5sum $BAR/new_nn.py | cut -c1-8), scripts $(cd $X && md5sum p13_gen.py p13_round.sh p13_machine.sh p13c_setup.py p13_compare.py | cut -c1-8 | tr '\n' ' ')"
  for R in 1 2 3 4; do
    bash $X/p13_round.sh $ARM $R > $E/round$R.log 2>&1 || stop "arm $ARM round $R failed (see $E/round$R.log)"
    log "$ARM $(tail -1 $E/round$R.log | cut -c23-)"
  done
done
ARMS=""; for ARM in "$@"; do ARMS="$ARMS $TOP/$ARM"; done
python3 $X/p7_select.py $VER $TOP/$1/g1/bar $ARMS || stop "selection"
bash $X/p1_waitmem.sh || stop "GPU memory"
log "verification start (run \"record\" = the P13 base)"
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
  C=$TOP/P13c_$TAG
  python3 $X/p13c_setup.py $VER/decision.json $C $BASE $DF || stop "P13c setup"
  bash $X/p1_waitmem.sh || stop "GPU memory"
  log "P13c start (fresh session)"
  ( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $C --epochs 1 --wait_gpu_mib 4000 > $C.log 2>&1 ) || stop "P13c"
  python3 $X/p7_decide.py $C > /dev/null || stop "P13c decision"
  log "P13c done"
fi
for ARM in "$@"; do
  python3 $X/p7b_arm_summary.py $TOP/$ARM $BASE > $TOP/$ARM/arm_summary.txt 2>&1 || stop "summary $ARM"
done
python3 $X/p13_compare.py W=$TOP/W/summary_1to8.json N=$TOP/N/summary_1to8.json > $TOP/compare.txt 2>&1 || stop "compare"
log "P13 machine finished ($*); summaries and compare.txt written once"
