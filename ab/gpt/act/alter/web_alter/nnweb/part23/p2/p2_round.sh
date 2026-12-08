#!/bin/bash
# P2 one round (R = 1..4), on .57: pretrained designer, training fixed to the record's (protocol P2_protocol.md).
# = p1_round.sh (05588245) with p2_gen.py, p2_prm.py (record settings for every design), ROOT and seeds of P2.
# Guards as P1 Amendment 4: p1_waitmem.sh (20,000 MiB free) before screening; per training, wait while any other
# process uses more than 4,000 MiB.
set -u
R=$1; ROOT=~/P2_qwen38_pretrained-architecture_training-fixed_1epoch; E=$ROOT/g1; S=~/e15; X=~/p2; P1=~/p1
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
  ( cd ~/nn-gpt && python $P1/p1_library.py $E/lib_r$R $E/parents_r$R.json > /dev/null ) || fail "library"
  LIB=$E/lib_r$R/extra_library_parents.json; P="--parents $E/parents_r$R.json"
else
  LIB=$ROOT/lib/extra_library.json
fi
seed=$((50000 + 100 * R))
log "generate round $R (seed $seed)"
cd ~/nn-gpt-exp5 && export PYTHONPATH=~/nn-gpt-exp5
python $X/p2_gen.py --sigs $S/dataset_sigs.npz --base $BAR/new_nn.py --base_acc $(cat $BAR/base_acc.txt) \
  --refs $BAR/refs.txt $P --set $ROOT/lib/set_p1.csv \
  --extra_info $LIB --target_epochs 1 --max_new_tokens 8192 --workers 1 --vllm_url $URL --vllm_model $M \
  --samples 10 --seed $seed --out $E/gen --name r${R}_s3 > $E/gen/r${R}_s3.log 2>&1 || fail "generation (see log)"
grep "^\[exp5\] done" $E/gen/r${R}_s3.log
python3 $X/p2_prm.py $E/gen/r${R}_s3 || fail "settings"
python3 $S/e15_screen_setup.py $E/screen/r$R $BAR $E/empty $E/empty $E/empty $E/gen/r${R}_s3 || fail "screen setup"
bash $P1/p1_waitmem.sh || fail "GPU memory not free"
log "screen round $R"
cd ~/nn-gpt && python /home/shah/e13/retrain_exp_e14.py --out $E/screen/r$R --epochs 1 --wait_gpu_mib 4000 > $E/screen/r$R.log 2>&1 \
  || fail "screen training"
log "round $R done: $(find $E/screen/r$R -name eval_info.json | wc -l) trained, $(find $E/screen/r$R -name error.txt | wc -l) errors"
