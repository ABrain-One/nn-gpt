#!/bin/bash
# E20 one round (G = generation 1..3, R = 1..4), on .56. = e19_round.sh (653fdb91) with two arms in the same round:
#   k0: e19_gen.py (f2c298bd, unchanged) with the library (+ the arm's own parents from round 2) as in E19;
#   k1: the same, with partI_knowledge.txt appended to that text (e20_know.py). Nothing else differs.
# Same seeds for both arms (60000 + 1000*G + 100*R + k). The arms are generated one after the other with --workers 2
# (the endpoint allows 2 parallel requests); the arm that goes first alternates by round (odd R: k0 first). Both arms
# and the base are screened in one interleaved session (e20_screen_setup.py). Training fixed as E17-E19.
set -u
G=$1; R=$2; E=~/E20_qwen38_partI-knowledge-vs-none_refinement_1epoch/g$G; S=~/e15; X=~/e20
KNOW=$X/partI_knowledge.txt
URL=http://132.187.14.67:30005/v1; M=qwen38-27b; BAR=$E/bar
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAIL: $*"; exit 1; }
[ -e $E/screen/r$R ] && fail "round $R exists"
mkdir -p $E/gen $E/screen
[ -f $BAR/new_nn.py ] || fail "bar folder missing"
[ "$(md5sum $KNOW | cut -c1-8)" = "761de4c6" ] || fail "knowledge file md5"
curl -s -m 10 $URL/models | grep -q "\"$M\"" || fail "$M not served at $URL"
source ~/nn-gpt/.venv/bin/activate
declare -A LIB PAR
for a in k0 k1; do
  if [ "$R" -gt 1 ]; then
    prev=""; for i in $(seq 1 $((R - 1))); do prev="$prev $E/screen/r$i"; done
    python3 $X/e20_parents.py $a $E/parents_r${R}_$a.json $prev > /dev/null || fail "parents $a"
    python3 $S/e15_library.py $S/dataset_code_epoch1.jsonl $E/lib_r${R}_$a $E/parents_r${R}_$a.json > /dev/null \
      || fail "library $a"
    L=$E/lib_r${R}_$a/extra_library_parents.json; PAR[$a]="--parents $E/parents_r${R}_$a.json"
  else
    L=$S/lib/extra_library.json; PAR[$a]=""
  fi
  if [ $a = k1 ]; then
    python3 $X/e20_know.py $L $KNOW $E/know_r${R}_k1.json || fail "knowledge"
    L=$E/know_r${R}_k1.json
  fi
  LIB[$a]=$L
done
seed=$((60000 + 1000 * G + 100 * R))
if [ $((R % 2)) -eq 1 ]; then ARMS="k0 k1"; else ARMS="k1 k0"; fi
cd ~/nn-gpt-exp5 && export PYTHONPATH=~/nn-gpt-exp5
for a in $ARMS; do
  log "generate round $R arm $a (seed $seed)"
  python ~/e19/e19_gen.py --sigs $S/dataset_sigs.npz --base $BAR/new_nn.py --base_acc $(cat $BAR/base_acc.txt) \
    --refs $BAR/refs.txt ${PAR[$a]} --set $S/lib/set_record.csv \
    --extra_info ${LIB[$a]} --target_epochs 1 --max_new_tokens 8192 --workers 2 --vllm_url $URL --vllm_model $M \
    --samples 10 --seed $seed --out $E/gen --name r${R}_$a > $E/gen/r${R}_$a.log 2>&1 || fail "generation $a (see log)"
  grep "^\[exp5\] done" $E/gen/r${R}_$a.log
  python3 ~/e17/e17_fix_prm.py $E/gen/r${R}_$a || fail "settings $a"
done
python3 $X/e20_screen_setup.py $E/screen/r$R $BAR $E/gen/r${R}_k0 $E/gen/r${R}_k1 || fail "screen setup"
log "screen round $R"
cd ~/nn-gpt && python /home/shah/e13/retrain_exp_e14.py --out $E/screen/r$R --epochs 1 > $E/screen/r$R.log 2>&1 \
  || fail "screen training"
log "round $R done: k0 $(find $E/screen/r$R/k0 -name eval_info.json | wc -l), k1 $(find $E/screen/r$R/k1 -name eval_info.json | wc -l) trained, $(find $E/screen/r$R -name error.txt | wc -l) errors"
