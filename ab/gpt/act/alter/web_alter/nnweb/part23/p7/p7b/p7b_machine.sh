#!/bin/bash
# P7b runner on .57 (protocol P7_protocol.md, Amendment 2): waits until P7 (p7_machine.sh) has finished, then rounds 5-8
# for each given band (p7b_round.sh: p7b_gen.py restores changed training functions), one verification session:
# record + the best design of rounds 5-8 of each band, 10 each (p7b_select.py); p7_decide.py; P7bc for accepted bands;
# arm summaries over rounds 1-8 (p7b_arm_summary.py). OOM retries as p7_round.sh / p7_machine.sh.
# Usage: nohup bash ~/p7/p7b_machine.sh L1 L2 L3 > ~/p7/all_57c.log 2>&1 < /dev/null &
set -u
X=~/p7; TOP=~/P7_ladder_1epoch; DF=$(cat $X/dataframe_path.txt)
log() { echo "[$(date '+%F %T')] $*"; }
stop() { log "STOPPED: $*"; exit 1; }
while pgrep -f "^bash /home/shah/p7/p7_machine.sh" > /dev/null; do sleep 300; done
log "P7 finished; P7b start, bands $*, scripts $(cd $X && md5sum p7b_gen.py p7b_round.sh p7b_machine.sh p7b_select.py p7b_arm_summary.py | cut -c1-8 | tr '\n' ' ')"
VER=$TOP/verify_b_$(echo "$@" | tr ' ' '_')
[ -e $VER ] && stop "$VER exists"
for BAND in "$@"; do
  E=$TOP/$BAND/g1
  [ -e $E/screen/r4 ] || stop "$BAND has no round 4"
  for R in 5 6 7 8; do
    bash $X/p7b_round.sh $BAND $R > $E/round$R.log 2>&1 || stop "band $BAND round $R failed (see $E/round$R.log)"
    log "$BAND $(tail -1 $E/round$R.log | cut -c23-)"
  done
done
ARMS=""; for BAND in "$@"; do ARMS="$ARMS $TOP/$BAND"; done
python3 $X/p7b_select.py $VER $TOP/$1/g1/bar $ARMS || stop "selection"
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
  C=$TOP/P7bc_$(echo "$@" | tr ' ' '_')
  python3 $X/p7c_setup.py $VER/decision.json $C $X/record_97.py $DF || stop "P7bc setup"
  bash $X/p1_waitmem.sh || stop "GPU memory"
  log "P7bc start (fresh session)"
  ( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $C --epochs 1 --wait_gpu_mib 4000 > $C.log 2>&1 ) || stop "P7bc"
  python3 $X/p7_decide.py $C > /dev/null || stop "P7bc decision"
  log "P7bc done"
fi
for BAND in L1 L2 L3 L4; do
  [ -d $TOP/$BAND ] && { python3 $X/p7b_arm_summary.py $TOP/$BAND $X/record_97.py > $TOP/$BAND/arm_summary_1to8.txt 2>&1 || stop "summary $BAND"; }
done
log "P7b finished; summaries over all rounds written once"
