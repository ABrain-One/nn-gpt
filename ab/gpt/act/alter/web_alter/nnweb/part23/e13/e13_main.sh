#!/bin/bash
# E13 MAIN RUN on .57 (protocol pre-registered 11 Nov in the experiment log, before this script first runs).
# Steps, each skipped when its DONE marker exists (so the script can be run again after an error and resumes):
#   1 inputs: pool copied from the pilot (fixed queries naming no network), ranking of the forced architectures
#   2 generation (Qwen3.8 4-bit, 2 parallel requests, target 1 epoch, smoke tests on the GPU with CPU fallback):
#     force1-3 (3 samples each), own (9), small (5, E10 prompt), r18 (2, forced CIFAR ResNet-18); structure; lock
#   3 screen: every built model once + 3 originals per network, 1 epoch, interleaved (retrain_exp.py); lock
#   4 selection (e13_select.py: best screened model per arm above the originals' mean); lock
#   5 verify: each candidate 5 times + the original 5 times, 1 epoch, interleaved, new session; lock
#   6 report (e13_report.py: Rules 1-5)
# Usage: nohup bash ~/e13/e13_main.sh > ~/E13_main_run.log 2>&1 &
set -u
E=~/E13_qwen38_replace-and-verify_web-forced-vs-own_27nets; S=~/e13
URL=http://132.187.14.67:30005/v1; M=qwen38-27b
SET=~/E9_qwen36_find-and-verify_noweb_27nets/generation/set_exp7.csv
POOL=~/E13_pilot/pool/pool.json
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAILED: $*"; exit 1; }
done_() { [ -f $E/DONE_$1 ]; }
mark() { date '+%F %T' > $E/DONE_$1; log "step $1 done"; }
manifest() { (cd $E && find "$1" -type f | sort | xargs md5sum > $E/manifest_$1.md5) && log "manifest $1: $(wc -l < $E/manifest_$1.md5) files"; }
mkdir -p $E
source ~/nn-gpt/.venv/bin/activate || fail "venv"

if ! done_ 1; then
  log "1 inputs"
  [ -e $E/inputs ] && fail "$E/inputs exists without DONE_1; check by hand"
  mkdir -p $E/inputs
  (cd $S && md5sum *.py *.sh > $E/inputs/scripts.md5)
  cp $SET $E/inputs/set_e13.csv && cp $POOL $E/inputs/pool.json && md5sum $E/inputs/set_e13.csv $E/inputs/pool.json
  python $S/e13_rank_main.py $E/inputs/pool.json $E/inputs/set_e13.csv $E/inputs/rank 4 85 || fail "rank"
  chmod -R a-w $E/inputs; mark 1
fi

if ! done_ 2; then
  log "2 generation"
  curl -s -m 10 $URL/models | grep -q "\"$M\"" || fail "$M not served at $URL"
  cd ~/nn-gpt-exp5 || fail "worktree"
  G="--set $E/inputs/set_e13.csv --target_epochs 1 --max_new_tokens 8192 --workers 2 --vllm_url $URL --vllm_model $M --out $E/generation"
  gen() {  # name arm samples seed [notes]
    [ -f $E/generation/$1/results.jsonl ] && [ "$(wc -l < $E/generation/$1/results.jsonl)" -ge "$((27 * $3))" ] \
      && { log "  $1 already complete"; return 0; }
    [ -e $E/generation/$1 ] && fail "$E/generation/$1 is incomplete; move it aside by hand and run again"
    local x=""; [ -n "${5:-}" ] && x="--extra_info $5"
    PYTHONPATH=$HOME/nn-gpt-exp5 python $S/e13_gen.py --arm $2 $G --seed $4 --samples $3 $x --name $1 \
      > $E/generation_$1.log 2>&1 || fail "generation $1 (see $E/generation_$1.log)"
    grep "^\[exp5\] done" $E/generation_$1.log
  }
  for f in $E/inputs/rank/f*.json; do
    k=$(basename $f .json); k=${k#f}
    gen force$k force 3 $((14000 + 100 * k)) $f
  done
  gen own own 9 14500
  gen small small 5 14700
  gen r18 force 2 14800 $E/inputs/rank/r18.json
  RUNS=$(ls -d $E/generation/*/ | sed 's#/$##')
  (cd ~/nn-gpt && CUDA_VISIBLE_DEVICES="" python $S/e13_classify.py $RUNS > $E/structure_generation.txt 2>&1) || fail "structure"
  cat $E/structure_generation.txt | grep -v Warning
  chmod -R a-w $E/generation && manifest generation
  python ~/thesis_evidence/e12_originals.py 3 $E/originals_screen $RUNS || fail "screen originals"
  chmod -R a-w $E/originals_screen; mark 2
fi

train() {  # phase out runs... ; resumable
  local out=$1; shift
  log "  training -> $out"
  while pgrep -u "$USER" -f "retrain_exp[.]py" > /dev/null; do sleep 300; done
  (cd ~/nn-gpt && python ~/thesis_evidence/retrain_exp.py --out $out --epochs 1 "$@" > $out.log 2>&1) \
    || fail "training (see $out.log)"
  tail -n 1 $out.log
}

if ! done_ 3; then
  log "3 screen"
  (cd $E && md5sum -c --quiet manifest_generation.md5) || fail "generation differs from its manifest"
  R=""; for d in $E/generation/*/; do n=$(basename $d); R="$R --run $n=$E/generation/$n"; done
  train $E/screen57 $R --originals $E/originals_screen
  chmod -R a-w $E/screen57 && manifest screen57; mark 3
fi

if ! done_ 4; then
  log "4 selection"
  python $S/e13_select.py $E/selection $E/screen57 || fail "selection"
  chmod -R a-w $E/selection; mark 4
fi

if ! done_ 5; then
  log "5 verify"
  R=""; for a in force own small r18; do [ -s $E/selection/verify_$a/results.jsonl ] && R="$R --run verify_$a=$E/selection/verify_$a"; done
  train $E/verify57 $R --originals $E/selection/verify_originals
  chmod -R a-w $E/verify57 && manifest verify57; mark 5
fi

log "6 report"
python $S/e13_report.py $E/inputs/set_e13.csv $E/selection/candidates.json $E/verify57 > $E/report.txt 2>&1 || fail "report"
grep -E "Rule [1-5]|PASSES|FAILS" $E/report.txt
log "E13 MAIN DONE: $E/report.txt"
