#!/bin/bash
# P1 runner on .57 (protocol P1_protocol.md): 3 generations of the pretrained designer ladder. Each generation = 4 rounds
# of 10 proposals (p1_round.sh), screening, best 2 + base verified 10x each (e18_select.py), e18_decide.py; an accepted
# candidate (code and settings) is the next base, otherwise the base stays. Log: counts and ACCEPTED / NOT ACCEPTED.
# Usage: nohup bash /home/shah/p1/p1_all.sh BASE_ACC > ~/P1_qwen38_pretrained-designer-ladder_1epoch/all.log 2>&1 < /dev/null &
#   BASE_ACC = the P0 mean / 100 (fixed in the experiment log before the start)
set -u
ACC=$1
ROOT=~/P1_qwen38_pretrained-designer-ladder_1epoch
DF=~/E14_gate1_record-vs-top5_1epoch/record/synth_nn/B0/dataframe.df
log() { echo "[$(date '+%F %T')] $*"; }
stop() { log "STOPPED: $*"; exit 1; }
BASE_DIR=""; BASE=~/p0/record_97.py
[ "$(md5sum $BASE | cut -c1-8)" = "37e8bbd4" ] || stop "start base md5"
REFS=$ROOT/refs.txt; touch $REFS
if [ ! -f $ROOT/lib/extra_library.json ]; then
  ( cd ~/nn-gpt && source .venv/bin/activate && python /home/shah/p1/p1_library.py $ROOT/lib ) || stop "library"
fi
for G in 1 2 3; do
  E=$ROOT/g$G; BAR=$E/bar
  [ -e $E ] && stop "generation $G exists"
  mkdir -p $BAR
  if [ -z "$BASE_DIR" ]; then
    cp $BASE $BAR/new_nn.py && cp $DF $BAR/dataframe.df \
      && echo '{"lr": 0.01, "batch": 32, "momentum": 0.9, "dropout": 0.2, "transform": "norm_256_flip"}' > $BAR/prm_override.json \
      || stop "bar folder g$G"
  else
    cp $BASE_DIR/new_nn.py $BASE_DIR/prm_override.json $BAR/ && cp $DF $BAR/dataframe.df || stop "bar folder g$G"
  fi
  echo "P1 g$G base" > $BAR/prm_source.txt && echo $ACC > $BAR/base_acc.txt && cp $REFS $BAR/refs.txt || stop "bar g$G"
  log "generation $G start, base $(md5sum $BAR/new_nn.py | cut -c1-8), settings $(cat $BAR/prm_override.json)"
  for R in 1 2 3 4; do
    bash /home/shah/p1/p1_round.sh $G $R > $E/round$R.log 2>&1 || stop "g$G round $R failed (see round$R.log)"
    log "g$G $(tail -1 $E/round$R.log | cut -c23-)"
  done
  python3 /home/shah/p1/e18_select.py $E $BAR || stop "g$G selection"
  log "g$G verification start"
  ( cd ~/nn-gpt && source .venv/bin/activate && python /home/shah/e13/retrain_exp_e14.py --out $E/verify --epochs 1 \
      > $E/verify.log 2>&1 ) || stop "g$G verification"
  log "g$G verification: $(find $E/verify -name eval_info.json | wc -l)/30 trained, $(find $E/verify -name error.txt | wc -l) errors"
  dec=$(python3 /home/shah/p1/e18_decide.py $E) || stop "g$G decision"
  log "g$G $dec"
  if [ "$dec" = "ACCEPTED" ]; then
    printf "%s\t%s\n" "$BAR/new_nn.py" "P1 base of generation $G" >> $REFS
    NB=$(python3 -c "import json; print(json.load(open('$E/decision.json'))['next_base'])")
    BASE_DIR=$(dirname $NB)
    ACC=$(python3 -c "import json; print(json.load(open('$E/decision.json'))['next_base_acc'])")
  fi
done
log "P1 finished (3 generations)"
