#!/bin/bash
# Exp 8 training on .57 (amendment 2 Nov): lines 6-9, 15, 27-30 and 36-58 of exp8_run.sh, unchanged. DGX run stopped (too slow).
set -u
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAILED: $*"; exit 1; }
manifest() { (cd ~ && find "$1" -type f | sort | xargs md5sum > ~/manifest_exp8_$2.md5) && log "manifest $2: $(wc -l < ~/manifest_exp8_$2.md5) files"; }
for d in ~/exp8_d ~/exp8_v ~/exp8_runs/candidates.json; do [ -e "$d" ] && fail "$d exists"; done
(cd ~ && md5sum -c --quiet manifest_exp8_gen.md5) || fail "generation changed since the lock"
source ~/nn-gpt/.venv/bin/activate || fail "venv"
log "3/8 wait for Exp 7 to finish (its training uses the GPU)"
until grep -q "EXP 7 DONE\|FAILED" ~/exp7_run.log 2>/dev/null; do sleep 600; done
grep -q "EXP 7 DONE" ~/exp7_run.log || fail "Exp 7 failed; Exp 8 training not started"
log "Exp 7 finished"
log "5/8 phase 1 training"
cd ~/nn-gpt || fail "nn-gpt"
python ~/thesis_evidence/retrain_exp.py --out ~/exp8_d --epochs 2 --samples 5 --run qwen=$HOME/exp8_runs/discovery \
  --originals $HOME/exp8_runs/discovery_originals > ~/exp8_train_d.log 2>&1 || fail "phase 1 training"
tail -n 1 ~/exp8_train_d.log
chmod -R a-w ~/exp8_d && manifest exp8_d train_d

log "6/8 selection"
python ~/thesis_evidence/exp7_select.py ~/exp8_d ~/exp8_runs > ~/exp8_select.txt 2>&1 || fail "selection (see ~/exp8_select.txt)"
head -n 1 ~/exp8_select.txt
chmod -R a-w ~/exp8_runs/verify_candidates ~/exp8_runs/verify_originals ~/exp8_runs/candidates.json

log "7/8 phase 2 training"
python ~/thesis_evidence/retrain_exp.py --out ~/exp8_v --epochs 2 --run candidates=$HOME/exp8_runs/verify_candidates \
  --originals $HOME/exp8_runs/verify_originals > ~/exp8_train_v.log 2>&1 || fail "phase 2 training"
tail -n 1 ~/exp8_train_v.log
chmod -R a-w ~/exp8_v && manifest exp8_v train_v

log "8/8 report"
python ~/thesis_evidence/exp7_report.py ~/exp8_d ~/exp8_v ~/exp8_runs/candidates.json > ~/exp8_report.txt 2>&1 \
  || fail "report (see ~/exp8_report.txt)"
cp ~/exp8_report.txt ~/exp8_select.txt ~/thesis_evidence/
log "EXP 8 DONE: ~/exp8_report.txt"
