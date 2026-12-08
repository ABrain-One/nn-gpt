#!/bin/bash
# P11 pre-check on .57 WHILE P10 RUNS (CPU only, never the GPU): md5, base file for N, dataframe, build of all cells,
# verification with the real ImageNet weights on the CPU (parameters, groups, forward, learn). The GPU memory test runs
# inside p11_all.sh after P10 has finished.
set -u
X=~/p11; ok=1; say() { echo "[precheck P11] $*"; }
[ -e ~/P11_backbone-recipe-grid_1epoch ] && { say "output exists"; ok=0; }
say "host $(hostname); md5: $(cd $X && md5sum p11_build.py p11_verify.py p11_setup.py p11_report.py p11_report_core.py p11_winners.py p11_all.sh scipy_free_t.py retrain_exp_e14.py p1_waitmem.sh record_97.py p4_B_record_recipe.py p4_D_V1_recipe.py | cut -c1-8 | tr '\n' ' ')"
say "base for N: $(md5sum ~/p6/base_p5f_cand1.py 2>&1 | cut -c1-8) (expected 79cb69be)"
DF=""; for f in $(cat ~/p10/dataframe_path.txt 2>/dev/null) ~/E14_gate1_record-vs-top5_1epoch/record/synth_nn/B0/dataframe.df ~/p4/dataframe.df ~/p3/dataframe.df; do
  [ -f $f ] && [ "$(md5sum $f | cut -c1-8)" = "b337aedc" ] && { DF=$f; break; }; done
[ -n "$DF" ] && { echo $DF > $X/dataframe_path.txt; say "dataframe $DF b337aedc"; } || { say "no dataframe b337aedc"; ok=0; }
say "P10 running: $(pgrep -fc '^bash /home/shah/p10/p10_all.sh') process(es) (P11 waits for it)"
T=/tmp/p11pre; rm -rf $T; mkdir -p $T
python3 $X/p11_build.py $T/cells ~/p6/base_p5f_cand1.py > $T/build.txt 2>&1 || ok=0
sed 's/^/[precheck P11] cell /' $T/build.txt
source ~/nn-gpt/.venv/bin/activate
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 19 python $X/p11_verify.py $T/cells --real > $T/verify.txt 2>&1
grep -E "params|VERIFY|Error|ERROR" $T/verify.txt | cut -c1-260 | sed 's/^/[precheck P11] /'
if ! grep -q "VERIFY ALL OK" $T/verify.txt; then
  bad=$(grep -E -- "-> FAIL" $T/verify.txt | awk '{print $1}' | sort -u | tr '\n' ' ')
  [ "$bad" = "N " ] && say "N fails: it will be left out (protocol); the other cells are fine" || { say "FAILED: ${bad:-crash}"; ok=0; }
fi
grep -q "^N not built" /dev/null $T/build.txt 2>/dev/null && say "N not built (left out by protocol)"
[ $ok = 1 ] && say "ALL OK" || say "NOT OK (see above)"
