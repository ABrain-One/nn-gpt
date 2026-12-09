#!/bin/bash
# P12 runner for one machine (protocol P12_protocol.md) = p9_machine.sh (0f4c786a) without the donor pool, base = the P12
# base (base_p12.py: P11 Srec with the general train_setup; EfficientNet-V2-S + one-epoch recipe, 97.26% mean of 20):
# the given arms one after the other (4 rounds each, p12_round.sh), then one verification session: base + the best
# screened design of each arm, 10 each (p7_select.py); p7_decide.py (each arm vs the base, Welch 95%); P12c (fresh
# session: base + accepted designs, 10 each) for accepted arms; summaries (p7b_arm_summary.py against the base).
# Usage: nohup bash ~/p12/p12_machine.sh F > ~/p12/all_F.log 2>&1 < /dev/null &   (one arm per machine, or F P)
set -u
X=~/p12; TOP=~/P12_designer-on-V2S-recipe_1epoch; ACC=0.9726; DF=$(cat $X/dataframe_path.txt); BASE=$X/base_p12.py
log() { echo "[$(date '+%F %T')] $*"; }
stop() { log "STOPPED: $*"; exit 1; }
[ "$(md5sum $BASE | cut -c1-8)" = "062df466" ] || stop "base md5"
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
    && echo "P12 base = P11 Srec (general train_setup)" > $BAR/prm_source.txt && echo $ACC > $BAR/base_acc.txt && : > $BAR/refs.txt || stop "bar"
  log "P12 arm $ARM start, base $(md5sum $BAR/new_nn.py | cut -c1-8), scripts $(cd $X && md5sum p12_gen.py p12_round.sh p12_machine.sh p12c_setup.py | cut -c1-8 | tr '\n' ' ')"
  for R in 1 2 3 4; do
    bash $X/p12_round.sh $ARM $R > $E/round$R.log 2>&1 || stop "arm $ARM round $R failed (see $E/round$R.log)"
    log "$ARM $(tail -1 $E/round$R.log | cut -c23-)"
  done
done
ARMS=""; for ARM in "$@"; do ARMS="$ARMS $TOP/$ARM"; done
python3 $X/p7_select.py $VER $TOP/$1/g1/bar $ARMS || stop "selection"
bash $X/p1_waitmem.sh || stop "GPU memory"
log "verification start (run \"record\" = the P12 base)"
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
  C=$TOP/P12c_$TAG
  python3 $X/p12c_setup.py $VER/decision.json $C $BASE $DF || stop "P12c setup"
  bash $X/p1_waitmem.sh || stop "GPU memory"
  log "P12c start (fresh session)"
  ( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $C --epochs 1 --wait_gpu_mib 4000 > $C.log 2>&1 ) || stop "P12c"
  python3 $X/p7_decide.py $C > /dev/null || stop "P12c decision"
  log "P12c done"
fi
for ARM in "$@"; do
  python3 $X/p7b_arm_summary.py $TOP/$ARM $BASE > $TOP/$ARM/arm_summary.txt 2>&1 || stop "summary $ARM"
done
log "P12 machine finished ($*); summaries written once"
