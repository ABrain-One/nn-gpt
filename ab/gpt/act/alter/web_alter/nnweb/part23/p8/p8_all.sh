#!/bin/bash
# P8 runner on .58 (protocol P8_protocol.md): stage 1 search (32 trainings), stage 2 verification (40), report once.
# Usage: nohup bash ~/p8/p8_all.sh > ~/p8/all.log 2>&1 < /dev/null &
set -u
X=~/p8; ROOT=~/P8_hpo_record-vs-P5cand1_1epoch; DF=$(cat $X/dataframe_path.txt)
log() { echo "[$(date '+%F %T')] $*"; }
stop() { log "STOPPED: $*"; exit 1; }
[ "$(md5sum $X/record_97.py | cut -c1-8)" = "37e8bbd4" ] || stop "record md5"
[ "$(md5sum $X/base_p5f_cand1.py | cut -c1-8)" = "79cb69be" ] || stop "base md5"
[ -e $ROOT ] && stop "$ROOT exists"
mkdir -p $ROOT
log "P8 start, scripts $(cd $X && md5sum p8_setup.py p8_select.py p8_report.py p8_all.sh | cut -c1-8 | tr '\n' ' ')"
python3 $X/p8_setup.py $ROOT/stage1 $X/record_97.py $X/base_p5f_cand1.py $DF || stop "stage 1 setup"
bash $X/p1_waitmem.sh || stop "GPU memory"
( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $ROOT/stage1 --epochs 1 --wait_gpu_mib 4000 \
    > $ROOT/stage1.log 2>&1 ) || stop "stage 1"
for t in 1 2 3; do  # Amendment 1: retry trainings lost to CUDA out-of-memory (another user's job), never others
  oom=$(find $ROOT/stage1 -name error.txt -exec grep -l "OutOfMemoryError" {} + 2>/dev/null | wc -l)
  [ "$oom" -eq 0 ] && break
  log "stage1 OOM retry $t: $oom trainings"
  for f in $(find $ROOT/stage1 -name error.txt -exec grep -l "OutOfMemoryError" {} + 2>/dev/null); do mv $f $f.oom$t; done
  bash $X/p1_waitmem.sh || stop "GPU memory"
  ( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $ROOT/stage1 --epochs 1 --wait_gpu_mib 4000 \
      >> $ROOT/stage1.log 2>&1 ) || stop "stage1 (retry $t)"
done
log "stage 1: $(find $ROOT/stage1 -name eval_info.json | wc -l)/32 trained, $(find $ROOT/stage1 -name error.txt | wc -l) errors"
python3 $X/p8_select.py $ROOT/stage1 $ROOT/stage2 $X/record_97.py $X/base_p5f_cand1.py $DF || stop "stage 2 setup"
bash $X/p1_waitmem.sh || stop "GPU memory"
( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $ROOT/stage2 --epochs 1 --wait_gpu_mib 4000 \
    > $ROOT/stage2.log 2>&1 ) || stop "stage 2"
for t in 1 2 3; do  # Amendment 1: retry trainings lost to CUDA out-of-memory (another user's job), never others
  oom=$(find $ROOT/stage2 -name error.txt -exec grep -l "OutOfMemoryError" {} + 2>/dev/null | wc -l)
  [ "$oom" -eq 0 ] && break
  log "stage2 OOM retry $t: $oom trainings"
  for f in $(find $ROOT/stage2 -name error.txt -exec grep -l "OutOfMemoryError" {} + 2>/dev/null); do mv $f $f.oom$t; done
  bash $X/p1_waitmem.sh || stop "GPU memory"
  ( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $ROOT/stage2 --epochs 1 --wait_gpu_mib 4000 \
      >> $ROOT/stage2.log 2>&1 ) || stop "stage2 (retry $t)"
done
log "stage 2: $(find $ROOT/stage2 -name eval_info.json | wc -l)/40 trained, $(find $ROOT/stage2 -name error.txt | wc -l) errors"
python3 $X/p8_report.py $ROOT > $ROOT/report.txt 2>&1 || stop "report"
log "P8 finished; report written once (report.txt)"
