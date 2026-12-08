#!/bin/bash
# E12 training on one machine (pre-registered 5 Nov): PHASE find (every change's 3 models and 3 originals per network)
# or verify (the chosen candidates and the originals, 5 each), for this machine's networks (inputs_split.json), 2 epochs,
# interleaved in one session (retrain_exp.py). Waits until no other training of ours runs on this GPU.
# Usage: bash e12_train.sh find|verify 57|56
set -u
E=~/E12_qwen38_web-find-and-verify_changes_web-vs-own_27nets
PHASE=$1; MACH=$2
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAILED: $*"; exit 1; }
OUT=$E/${PHASE}$MACH
[ -e $OUT ] && fail "$OUT exists"
ONLY=$(python3 -c "import json; print(','.join(json.load(open('$E/inputs_split.json'))['$MACH']))") || fail "split"
log "wait until no retrain_exp.py of ours runs here"
while pgrep -u "$USER" -f retrain_exp.py > /dev/null; do sleep 600; done
source ~/nn-gpt/.venv/bin/activate || fail "venv"
cd ~/nn-gpt || fail "nn-gpt"
if [ "$PHASE" = find ]; then
  (cd $E && md5sum -c --quiet manifest_generation.md5) || fail "generation differs from its manifest"
  RUNS=""; for r in web1 web2 web3 own1 own2 own3; do [ -d $E/generation/$r ] && RUNS="$RUNS --run $r=$E/generation/$r"; done
  ORIG=$E/originals_find
else
  RUNS="--run verify_web=$E/selection/verify_web --run verify_own=$E/selection/verify_own"
  ORIG=$E/selection/verify_originals
fi
log "$PHASE on $(hostname): networks $ONLY"
python ~/thesis_evidence/retrain_exp.py --out $OUT --epochs 2 --only "$ONLY" $RUNS --originals $ORIG \
  > $E/${PHASE}$MACH.log 2>&1 || fail "training (see $E/${PHASE}$MACH.log)"
tail -n 1 $E/${PHASE}$MACH.log
chmod -R a-w $OUT && (cd $E && find ${PHASE}$MACH -type f | sort | xargs md5sum > $E/manifest_${PHASE}$MACH.md5) \
  && log "manifest ${PHASE}$MACH: $(wc -l < $E/manifest_${PHASE}$MACH.md5) files"
log "E12 $PHASE $MACH DONE"
