#!/bin/bash
# P4 runner on .56 (protocol P4_protocol.md): one session, A-D x 15, interleaved; report once.
# Usage: nohup bash ~/p4/p4_all.sh > ~/P4_record-vs-V1_x_recipe_1epoch/all.log 2>&1 < /dev/null &
set -u
ROOT=~/P4_record-vs-V1_x_recipe_1epoch; X=~/p4; P3S=~/P3_record-backbones_readout-ablation_1epoch/session
log() { echo "[$(date '+%F %T')] $*"; }
stop() { log "STOPPED: $*"; exit 1; }
[ -e $ROOT/session ] && stop "session exists"
[ -f $P3S/run_order.txt ] || stop "P3 session missing"
pgrep -af '^python .*retrain_exp_e1[4]' && stop "another retrain is running"
python3 $X/p4_setup.py $X/variants $X/dataframe.df $ROOT/session || stop "setup"
bash $X/p4_waitmem.sh || stop "GPU memory"
log "session start"
( cd ~/nn-gpt && source .venv/bin/activate && python /home/shah/e13/retrain_exp_e14.py --out $ROOT/session --epochs 1 --wait_gpu_mib 4000 \
    > $ROOT/session.log 2>&1 ) || stop "session"
log "session: $(find $ROOT/session -name eval_info.json | wc -l)/60 trained, $(find $ROOT/session -name error.txt | wc -l) errors"
python3 $X/p4_report.py $ROOT/session $P3S > $ROOT/report.txt 2>&1 || stop "report"
log "P4 finished; report written once (report.txt)"
