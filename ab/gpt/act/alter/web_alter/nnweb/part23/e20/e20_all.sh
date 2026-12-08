#!/bin/bash
# E20 runner on .56 (protocol E20_protocol.md): 3 generations of the refinement ladder from step3 (E19 g3, 78.20%),
# each with two arms in the same rounds and sessions: k0 (E19 prompt) and k1 (E19 prompt + Part I knowledge).
# Each generation: 4 rounds (e20_round.sh), repeated screening of the 5 best per arm (e20_rescreen.py, 3 runs each, with
# the base), the 2 best per arm by fresh mean verified 10x against the base (e20_select.py), decision (e18_decide.py,
# unchanged: best of the verified candidates, accepted if its Welch 95% CI against the base is above 0).
# Accepted -> next base for both arms, otherwise the base stays. Log: counts and ACCEPTED / NOT ACCEPTED only.
# Usage: { nohup bash /home/shah/e20/e20_all.sh > ~/E20_qwen38_partI-knowledge-vs-none_refinement_1epoch/all.log 2>&1 < /dev/null & }
set -u
ROOT=~/E20_qwen38_partI-knowledge-vs-none_refinement_1epoch
REC=~/E14_gate1A_record-vs-top5-same-recipe_1epoch/record/synth_nn/B0
E19=~/E19_qwen38_refinement-ladder_fixed-recipe_1epoch
log() { echo "[$(date '+%F %T')] $*"; }
stop() { log "STOPPED: $*"; exit 1; }
train() {  # $1 = folder for retrain_exp_e14.py, $2 = log file
  ( cd ~/nn-gpt && source .venv/bin/activate && python /home/shah/e13/retrain_exp_e14.py --out $1 --epochs 1 > $2 2>&1 )
}
BASE=$E19/g3/verify/cand_1/synth_nn/B0/new_nn.py; ACC=0.7820
[ "$(md5sum $BASE | cut -c1-8)" = "2d3b5b81" ] || stop "start base md5 (E19 step3)"
REFS=$ROOT/refs.txt
if [ ! -f $REFS ]; then
  printf "%s\t%s\n" ~/e16b/models/rec_arch__rec_train.py "the record GenFractalNet" ~/e16b/models/rec_arch__e16_train.py \
    "E16b model C" ~/E17_candidates/e17_1.py "E17 model e17_1" ~/E17_candidates/e17_2.py "E17 model e17_2" \
    ~/E18_qwen38_architecture-ladder_fixed-recipe_1epoch/g4/verify/cand_1/synth_nn/B0/new_nn.py "E18 step1" \
    $E19/g2/verify/cand_1/synth_nn/B0/new_nn.py "E19 step2" > $REFS || stop "refs"
fi
for G in 1 2 3; do
  E=$ROOT/g$G; BAR=$E/bar
  [ -e $E ] && stop "generation $G exists"
  mkdir -p $BAR
  cp $BASE $BAR/new_nn.py && cp $REC/dataframe.df $BAR/dataframe.df \
    && echo '{"lr": 0.002, "batch": 128, "momentum": 0.75, "transform": "norm_32_flip"}' > $BAR/prm_override.json \
    && echo "fixed: E20 g$G base" > $BAR/prm_source.txt && echo $ACC > $BAR/base_acc.txt && cp $REFS $BAR/refs.txt \
    || stop "bar folder g$G"
  log "generation $G start, base $(md5sum $BAR/new_nn.py | cut -c1-8)"
  for R in 1 2 3 4; do
    bash /home/shah/e20/e20_round.sh $G $R > $E/round$R.log 2>&1 || stop "g$G round $R failed (see round$R.log)"
    log "g$G $(tail -1 $E/round$R.log | cut -c23-)"
  done
  python3 /home/shah/e20/e20_rescreen.py $E $BAR || stop "g$G rescreen setup"
  train $E/rescreen $E/rescreen.log || stop "g$G rescreen"
  log "g$G rescreen: $(find $E/rescreen -name eval_info.json | wc -l)/$(find $E/rescreen -name new_nn.py | wc -l) trained, $(find $E/rescreen -name error.txt | wc -l) errors"
  python3 /home/shah/e20/e20_select.py $E $BAR || stop "g$G selection"
  log "g$G verification start"
  train $E/verify $E/verify.log || stop "g$G verification"
  log "g$G verification: $(find $E/verify -name eval_info.json | wc -l)/$(find $E/verify -name new_nn.py | wc -l) trained, $(find $E/verify -name error.txt | wc -l) errors"
  dec=$(python3 /home/shah/e18/e18_decide.py $E) || stop "g$G decision"
  log "g$G $dec"
  if [ "$dec" = "ACCEPTED" ]; then
    printf "%s\t%s\n" "$BASE" "E20 base of generation $G" >> $REFS
    BASE=$(python3 -c "import json; print(json.load(open('$E/decision.json'))['next_base'])")
    ACC=$(python3 -c "import json; print(json.load(open('$E/decision.json'))['next_base_acc'])")
  fi
done
log "E20 finished (3 generations)"
