#!/bin/bash
# P9 one round (ARM C|S, R = 1..4) (protocol P9_protocol.md) = p7_round.sh (ddc8f727) with p9_gen.py --arm and --pool;
# seeds 95000 + 100*R + k in both arms (same donor pairs); thinking off; scripts from ~/p9; OOM retries as P7.
set -u
BAND=$1; R=$2; X=~/p9; ROOT=~/P9_combine_1epoch/$BAND; E=$ROOT/g1; BAR=$E/bar
URL=http://132.187.14.67:30005/v1; M=qwen38-27b
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAIL: $*"; exit 1; }
[ -e $E/screen/r$R ] && fail "round $R exists"
mkdir -p $E/gen $E/screen $E/empty/synth_nn
curl -s -m 10 $URL/models | grep -q "\"$M\"" || fail "$M not served at $URL"
source ~/nn-gpt/.venv/bin/activate
P=""
if [ "$R" -gt 1 ]; then
  prev=""; for i in $(seq 1 $((R - 1))); do prev="$prev $E/screen/r$i"; done
  python3 $X/e15_parents.py $E/parents_r$R.json $prev > /dev/null || fail "parents"
  ( cd ~/nn-gpt && python $X/p1_library.py $E/lib_r$R $E/parents_r$R.json > /dev/null ) || fail "library"
  LIB=$E/lib_r$R/extra_library_parents.json; P="--parents $E/parents_r$R.json"
else
  LIB=$ROOT/lib/extra_library.json
fi
seed=$((95000 + 100 * R))
log "generate round $R (arm $BAND, seed $seed)"
cd ~/nn-gpt-exp5 && export PYTHONPATH=~/nn-gpt-exp5
python $X/p9_gen.py --arm $BAND --pool ~/P9_combine_1epoch/pool.json --sigs ~/e15/dataset_sigs.npz --base $BAR/new_nn.py --base_acc $(cat $BAR/base_acc.txt) \
  --refs $BAR/refs.txt $P --set $ROOT/lib/set_p1.csv \
  --extra_info $LIB --target_epochs 1 --max_new_tokens 8192 --workers 1 --vllm_url $URL --vllm_model $M \
  --samples 10 --seed $seed --out $E/gen --name r${R}_s3 > $E/gen/r${R}_s3.log 2>&1 || fail "generation (see log)"
grep "^\[exp5\] done" $E/gen/r${R}_s3.log
python3 $X/p2_prm.py $E/gen/r${R}_s3 || fail "settings"
python3 $X/e15_screen_setup.py $E/screen/r$R $BAR $E/empty $E/empty $E/empty $E/gen/r${R}_s3 || fail "screen setup"
bash $X/p1_waitmem.sh || fail "GPU memory not free"
log "screen round $R"
cd ~/nn-gpt && python $X/retrain_exp_e14.py --out $E/screen/r$R --epochs 1 --wait_gpu_mib 4000 > $E/screen/r$R.log 2>&1 \
  || fail "screen training"
for t in 1 2 3; do  # Amendment 1: retry trainings lost to CUDA out-of-memory (another user's job), never others
  oom=$(find $E/screen/r$R -name error.txt -exec grep -l "OutOfMemoryError" {} + 2>/dev/null | wc -l)
  [ "$oom" -eq 0 ] && break
  log "OOM retry $t: $oom trainings"
  for f in $(find $E/screen/r$R -name error.txt -exec grep -l "OutOfMemoryError" {} + 2>/dev/null); do mv $f $f.oom$t; done
  bash $X/p1_waitmem.sh || fail "GPU memory not free"
  ( cd ~/nn-gpt && python $X/retrain_exp_e14.py --out $E/screen/r$R --epochs 1 --wait_gpu_mib 4000 >> $E/screen/r$R.log 2>&1 ) \
    || fail "screen training (retry $t)"
done
log "round $R done: $(ls -d $E/gen/r${R}_s3/synth_nn/B* 2>/dev/null | wc -l) with code, $(find $E/screen/r$R -name eval_info.json | wc -l) trained, $(find $E/screen/r$R -name error.txt | wc -l) errors"
