#!/bin/bash
# E18 one round (G = generation, R = 1..4), on .56. = e17_round.sh (bddadfad) for generation folder G, model to
# improve = G's bar (base), accuracy shown = bar/base_acc.txt, extra novelty references = bar/refs.txt; e18_gen.py.
# Training fixed as E17 (C's train_setup/learn, lr 0.002, batch 128, momentum 0.75, norm_32_flip). Parents (R > 1):
# the 3 best designs of this generation screened so far.
set -u
G=$1; R=$2; E=~/E18_qwen38_architecture-ladder_fixed-recipe_1epoch/g$G; S=~/e15; X=~/e18
URL=http://132.187.14.67:30005/v1; M=qwen38-27b; BAR=$E/bar
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAIL: $*"; exit 1; }
[ -e $E/screen/r$R ] && fail "round $R exists"
mkdir -p $E/gen $E/screen $E/empty/synth_nn
[ -f $BAR/new_nn.py ] || fail "bar folder missing"
curl -s -m 10 $URL/models | grep -q "\"$M\"" || fail "$M not served at $URL"
source ~/nn-gpt/.venv/bin/activate
P=""
if [ "$R" -gt 1 ]; then
  prev=""; for i in $(seq 1 $((R - 1))); do prev="$prev $E/screen/r$i"; done
  python3 $S/e15_parents.py $E/parents_r$R.json $prev > /dev/null || fail "parents"
  python3 $S/e15_library.py $S/dataset_code_epoch1.jsonl $E/lib_r$R $E/parents_r$R.json > /dev/null || fail "library"
  LIB=$E/lib_r$R/extra_library_parents.json; P="--parents $E/parents_r$R.json"
else
  LIB=$S/lib/extra_library.json
fi
seed=$((30000 + 1000 * G + 100 * R))
log "generate round $R (seed $seed)"
cd ~/nn-gpt-exp5 && export PYTHONPATH=~/nn-gpt-exp5
python $X/e18_gen.py --sigs $S/dataset_sigs.npz --base $BAR/new_nn.py --base_acc $(cat $BAR/base_acc.txt) \
  --refs $BAR/refs.txt $P --set $S/lib/set_record.csv \
  --extra_info $LIB --target_epochs 1 --max_new_tokens 8192 --workers 1 --vllm_url $URL --vllm_model $M \
  --samples 10 --seed $seed --out $E/gen --name r${R}_s3 > $E/gen/r${R}_s3.log 2>&1 || fail "generation (see log)"
grep "^\[exp5\] done" $E/gen/r${R}_s3.log
python3 ~/e17/e17_fix_prm.py $E/gen/r${R}_s3 || fail "settings"
python3 $S/e15_screen_setup.py $E/screen/r$R $BAR $E/empty $E/empty $E/empty $E/gen/r${R}_s3 || fail "screen setup"
log "screen round $R"
cd ~/nn-gpt && python /home/shah/e13/retrain_exp_e14.py --out $E/screen/r$R --epochs 1 > $E/screen/r$R.log 2>&1 \
  || fail "screen training"
log "round $R done: $(find $E/screen/r$R -name eval_info.json | wc -l) trained, $(find $E/screen/r$R -name error.txt | wc -l) errors"
