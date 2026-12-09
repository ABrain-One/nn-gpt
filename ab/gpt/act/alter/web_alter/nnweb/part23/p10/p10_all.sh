#!/bin/bash
# P10 runner on .57 (protocol P10_protocol.md): build cells, one session R/A/S x 10 (interleaved), OOM retries as P7,
# report once. Usage: nohup bash ~/p10/p10_all.sh > ~/p10/all.log 2>&1 < /dev/null &
set -u
X=~/p10; ROOT=~/P10_backbone-upgrade_V2S_1epoch; DF=$(cat $X/dataframe_path.txt)
log() { echo "[$(date '+%F %T')] $*"; }
stop() { log "STOPPED: $*"; exit 1; }
[ -e $ROOT ] && stop "$ROOT exists"
mkdir -p $ROOT
python3 $X/p10_build.py $ROOT/cells > $ROOT/cells.txt || stop "build"
log "P10 start, cells $(tr '\n' ' ' < $ROOT/cells.txt), scripts $(cd $X && md5sum p10_build.py p10_setup.py p10_report.py p10_all.sh | cut -c1-8 | tr '\n' ' ')"
python3 $X/p10_setup.py $ROOT/cells $DF $ROOT/session || stop "setup"
bash $X/p1_waitmem.sh || stop "GPU memory"
( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $ROOT/session --epochs 1 --wait_gpu_mib 4000 \
    > $ROOT/session.log 2>&1 ) || stop "session"
for t in 1 2 3; do
  oom=$(find $ROOT/session -name error.txt -exec grep -l "OutOfMemoryError" {} + 2>/dev/null | wc -l)
  [ "$oom" -eq 0 ] && break
  log "OOM retry $t: $oom trainings"
  for f in $(find $ROOT/session -name error.txt -exec grep -l "OutOfMemoryError" {} + 2>/dev/null); do mv $f $f.oom$t; done
  bash $X/p1_waitmem.sh || stop "GPU memory"
  ( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $ROOT/session --epochs 1 --wait_gpu_mib 4000 \
      >> $ROOT/session.log 2>&1 ) || stop "session (retry $t)"
done
log "session: $(find $ROOT/session -name eval_info.json | wc -l)/30 trained, $(find $ROOT/session -name error.txt | wc -l) errors"
python3 $X/p10_report.py $ROOT/session > $ROOT/report.txt 2>&1 || stop "report"
log "P10 finished; report written once (report.txt)"
