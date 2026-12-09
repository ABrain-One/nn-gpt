#!/bin/bash
# P1 resume on .58 (Amendment 4): continue the generation-2 verification started under Amendment 3 (finished trainings
# kept), decide, then generation 3 anew, rules as p1_all.sh (b36bc96c). Before every training: wait while any other
# process on the GPU uses more than 4,000 MiB (--wait_gpu_mib 4000); before every session: p1_waitmem.sh.
# Usage: nohup bash /home/shah/p1/p1_resume.sh BASE_ACC > ~/P1_qwen38_pretrained-designer-ladder_1epoch/resume.log 2>&1 < /dev/null &
#   BASE_ACC = the P0b mean / 100 (fixed in the experiment log before the start)
set -u
ACC=$1
ROOT=~/P1_qwen38_pretrained-designer-ladder_1epoch
DF=~/E14_gate1_record-vs-top5_1epoch/record/synth_nn/B0/dataframe.df
log() { echo "[$(date '+%F %T')] $*"; }
stop() { log "STOPPED: $*"; exit 1; }
verify_and_decide() {  # $1 = generation folder; an existing verify folder is continued (finished trainings kept)
  local E=$1
  [ -d $E/verify ] || python3 /home/shah/p1/e18_select.py $E $E/bar || stop "$(basename $E) selection"
  bash /home/shah/p1/p1_waitmem.sh || stop "GPU memory"
  log "$(basename $E) verification start"
  ( cd ~/nn-gpt && source .venv/bin/activate && python /home/shah/e13/retrain_exp_e14.py --out $E/verify --epochs 1 --wait_gpu_mib 4000 \
      > $E/verify.log 2>&1 ) || stop "$(basename $E) verification"
  log "$(basename $E) verification: $(find $E/verify -name eval_info.json | wc -l)/30 trained, $(find $E/verify -name error.txt | wc -l) errors"
  dec=$(python3 /home/shah/p1/e18_decide.py $E) || stop "$(basename $E) decision"
  log "$(basename $E) $dec"
}
REFS=$ROOT/refs.txt; BASE_DIR=""
# 1. generation 2: continue the verification started at 04:51 under Amendment 3
E=$ROOT/g2
[ -d $E/verify_void_58 ] || stop "Amendment 3 state missing"
[ -e $E/decision.json ] && stop "g2 already decided"
[ -d $E/verify ] || stop "g2 verify folder missing"
verify_and_decide $E
if [ "$dec" = "ACCEPTED" ]; then
  printf "%s\t%s\n" "$E/bar/new_nn.py" "P1 base of generation 2" >> $REFS
  BASE_DIR=$(dirname $(python3 -c "import json; print(json.load(open('$E/decision.json'))['next_base'])"))
  ACC=$(python3 -c "import json; print(json.load(open('$E/decision.json'))['next_base_acc'])")
fi
# 2. generation 3 anew (the interrupted .58 attempt of 21 Nov 00:47 is kept as g3_void_58, not used)
[ -d $ROOT/g3_void_58 ] && stop "g3_void_58 exists"
[ -d $ROOT/g3 ] && { mv $ROOT/g3 $ROOT/g3_void_58 || stop "void g3"; }
G=3; E=$ROOT/g$G; BAR=$E/bar
mkdir -p $BAR
if [ -z "$BASE_DIR" ]; then
  cp ~/p0/record_97.py $BAR/new_nn.py && cp $DF $BAR/dataframe.df \
    && echo '{"lr": 0.01, "batch": 32, "momentum": 0.9, "dropout": 0.2, "transform": "norm_256_flip"}' > $BAR/prm_override.json \
    || stop "bar g3"
else
  cp $BASE_DIR/new_nn.py $BASE_DIR/prm_override.json $BAR/ && cp $DF $BAR/dataframe.df || stop "bar g3"
fi
echo "P1 g$G base" > $BAR/prm_source.txt && echo $ACC > $BAR/base_acc.txt && cp $REFS $BAR/refs.txt || stop "bar g3"
log "generation $G start, base $(md5sum $BAR/new_nn.py | cut -c1-8), settings $(cat $BAR/prm_override.json)"
for R in 1 2 3 4; do
  bash /home/shah/p1/p1_round.sh $G $R > $E/round$R.log 2>&1 || stop "g$G round $R failed (see round$R.log)"
  log "g$G $(tail -1 $E/round$R.log | cut -c23-)"
done
verify_and_decide $E
log "P1 finished (3 generations; Amendments 3 and 4)"
