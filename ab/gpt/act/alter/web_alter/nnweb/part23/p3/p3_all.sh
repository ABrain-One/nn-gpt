#!/bin/bash
# P3 runner on .56 (protocol P3_protocol.md): one session, R + V1-V5, 10 trainings each, interleaved; report once.
# Usage: nohup bash ~/p3/p3_all.sh > ~/P3_record-backbones_readout-ablation_1epoch/all.log 2>&1 < /dev/null &
set -u
ROOT=~/P3_record-backbones_readout-ablation_1epoch; X=~/p3
log() { echo "[$(date '+%F %T')] $*"; }
stop() { log "STOPPED: $*"; exit 1; }
[ -e $ROOT/session ] && stop "session exists"
pgrep -af '^python .*retrain_exp_e1[4]' && stop "another retrain is running"
python3 $X/p3_setup.py $X/record_97.py $X/variants $X/dataframe.df $ROOT/session || stop "setup"
bash $X/p3_waitmem.sh || stop "GPU memory"
log "session start"
( cd ~/nn-gpt && source .venv/bin/activate && python /home/shah/e13/retrain_exp_e14.py --out $ROOT/session --epochs 1 --wait_gpu_mib 4000 \
    > $ROOT/session.log 2>&1 ) || stop "session"
log "session: $(find $ROOT/session -name eval_info.json | wc -l)/60 trained, $(find $ROOT/session -name error.txt | wc -l) errors"
python3 $X/p3_report.py $ROOT/session > $ROOT/report.txt 2>&1 || stop "report"
log "P3 finished; report written once (report.txt)"
