#!/bin/bash
# E13 PILOT TRAINING (dev networks only, never evidence; logged before it runs). Trains every built model of pilot
# rounds 2 and 3 once for 1 epoch, interleaved in one session with 3 trainings of each original (retrain_exp.py).
# Output ~/E13_pilot/train_pilot; report ~/E13_pilot/train_report.txt. Waits until no retrain_exp.py of ours runs.
set -u
E=~/E13_pilot; S=~/e13; T=$E/train_pilot
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAILED: $*"; exit 1; }
[ -e $T ] && fail "$T exists"
while pgrep -u "$USER" -f "retrain_exp[.]py" > /dev/null; do sleep 300; done
source ~/nn-gpt/.venv/bin/activate || fail "venv"
R2=$E/generation_r2; R3=$E/generation_r3
RUNS=""; GENS=""
for r in own web1 web2 web3 web4 small; do RUNS="$RUNS --run r2_$r=$R2/$r"; GENS="$GENS r2_$r=$R2/$r"; done
for r in force1 force2 force3 force4 cap; do RUNS="$RUNS --run r3_$r=$R3/$r"; GENS="$GENS r3_$r=$R3/$r"; done
log "originals: 3 per network"
python ~/thesis_evidence/e12_originals.py 3 $E/originals_pilot $R2/own $R2/web1 $R3/force1 || fail "originals"
cd ~/nn-gpt || fail "nn-gpt"
log "training, 1 epoch, interleaved"
python ~/thesis_evidence/retrain_exp.py --out $T --epochs 1 $RUNS --originals $E/originals_pilot > $E/train_pilot.log 2>&1 \
  || fail "training (see $E/train_pilot.log)"
tail -n 1 $E/train_pilot.log
python3 $S/e13_pilot_report.py $T $GENS | tee $E/train_report.txt
log "E13 PILOT TRAINING DONE"
