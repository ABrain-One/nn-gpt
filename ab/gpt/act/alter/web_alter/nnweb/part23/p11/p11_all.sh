#!/bin/bash
# P11 runner on .57 (protocol P11_protocol.md): waits for P10 to finish; builds the cells (N from ~/p6/base_p5f_cand1.py if
# it builds), one session of all cells x 10 (interleaved), OOM retries as P7, report once; then P11c automatically for
# the winning cells (at most 2, decided by p11_winners.py without printing accuracies): fresh session, R + winners x 10,
# report once. Usage: nohup bash ~/p11/p11_all.sh > ~/p11/all.log 2>&1 < /dev/null &
set -u
X=~/p11; ROOT=~/P11_backbone-recipe-grid_1epoch; DF=$(cat $X/dataframe_path.txt)
log() { echo "[$(date '+%F %T')] $*"; }
stop() { log "STOPPED: $*"; exit 1; }
session() {  # $1 = session dir
  bash $X/p1_waitmem.sh || stop "GPU memory"
  ( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $1 --epochs 1 --wait_gpu_mib 4000 > $1.log 2>&1 ) || stop "session $1"
  for t in 1 2 3; do
    oom=$(find $1 -name error.txt -exec grep -l "OutOfMemoryError" {} + 2>/dev/null | wc -l)
    [ "$oom" -eq 0 ] && break
    log "OOM retry $t: $oom trainings"
    for f in $(find $1 -name error.txt -exec grep -l "OutOfMemoryError" {} + 2>/dev/null); do mv $f $f.oom$t; done
    bash $X/p1_waitmem.sh || stop "GPU memory"
    ( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $1 --epochs 1 --wait_gpu_mib 4000 >> $1.log 2>&1 ) || stop "session $1 (retry $t)"
  done
  log "$(basename $1): $(find $1 -name eval_info.json | wc -l) trained, $(find $1 -name error.txt | wc -l) errors"
}
# wait for P10 and for any other retrain session (e.g. a P10c started by hand)
while pgrep -f "^bash /home/shah/p10/p10_all.sh" > /dev/null || pgrep -u "$(whoami)" -f "^python .*retrain_exp_e1[4]" > /dev/null; do sleep 300; done
[ -e $ROOT ] && stop "$ROOT exists"
mkdir -p $ROOT
python3 $X/p11_build.py $ROOT/cells ~/p6/base_p5f_cand1.py > $ROOT/cells.txt 2>&1 || stop "build (see cells.txt)"
log "P11 start, cells $(tr '\n' ' ' < $ROOT/cells.txt), scripts $(cd $X && md5sum p11_build.py p11_setup.py p11_report.py p11_report_core.py p11_winners.py p11_all.sh scipy_free_t.py | cut -c1-8 | tr '\n' ' ')"
bash $X/p1_waitmem.sh || stop "GPU memory"
( cd ~/nn-gpt && source .venv/bin/activate && python $X/p11_verify.py $ROOT/cells --real --gpu ) > $ROOT/verify_gpu.txt 2>&1
if ! grep -q "VERIFY ALL OK" $ROOT/verify_gpu.txt; then
  # protocol: N (optional) is left out if it fails; any other failing cell stops P11 before training
  bad=$(grep -E -- "-> FAIL" $ROOT/verify_gpu.txt | awk '{print $1}' | sort -u | tr '\n' ' ')
  [ "$bad" = "N " ] || stop "GPU verification failed for: $bad(see verify_gpu.txt); no training started"
  mkdir -p $ROOT/left_out && mv $ROOT/cells/N.py $ROOT/left_out/ && log "N left out (failed the GPU verification, see verify_gpu.txt)"
fi
log "GPU verification passed, peak MiB: $(grep -o "^[A-Za-z0-9]* .*peak [0-9]* MiB" $ROOT/verify_gpu.txt | awk '{print $1, $(NF-1)}' | tr '\n' ' ')"
python3 $X/p11_setup.py $ROOT/cells $DF $ROOT/session || stop "setup"
session $ROOT/session
python3 $X/p11_report.py $ROOT/session > $ROOT/report.txt 2>&1 || stop "report"
win=$(python3 $X/p11_winners.py $ROOT/session $ROOT/cells $ROOT/cells_c) || stop "winners"
log "P11 report written once; cells for confirmation: $win"
if [ "$win" != "NONE" ]; then
  python3 $X/p11_setup.py $ROOT/cells_c $DF $ROOT/P11c || stop "P11c setup"
  log "P11c start (fresh session)"
  session $ROOT/P11c
  python3 $X/p11_report.py $ROOT/P11c --confirm > $ROOT/report_P11c.txt 2>&1 || stop "P11c report"
fi
log "P11 finished; reports written once"
