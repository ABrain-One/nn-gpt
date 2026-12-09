#!/bin/bash
# Exp 8 = Exp 7 with Qwen3.8-27B (FP8, lab DGX) instead of Qwen3.6-27B. Pre-registered 1 Nov, before any run.
# Generation runs now on .57 (LLM on the DGX, smoke tests on the CPU so Exp 7's training keeps the GPU);
# training waits until Exp 7 is finished, so the two sessions never overlap. Stops at the first error.
# Start on .57:  nohup bash ~/thesis_evidence/exp8_run.sh > ~/exp8_run.log 2>&1 &
set -u
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAILED: $*"; exit 1; }
manifest() { (cd ~ && find "$1" -type f | sort | xargs md5sum > ~/manifest_exp8_$2.md5) && log "manifest $2: $(wc -l < ~/manifest_exp8_$2.md5) files"; }
URL=http://132.187.14.67:30038/v1
MODEL=qwen3.8-27b
for d in ~/exp8_runs/discovery ~/exp8_d ~/exp8_v ~/exp8_runs/candidates.json; do [ -e "$d" ] && fail "$d exists"; done
[ -f ~/exp7_runs/set_exp7.csv ] || fail "set_exp7.csv missing"
mkdir -p ~/exp8_runs
source ~/nn-gpt/.venv/bin/activate || fail "venv"

log "1/8 Qwen3.8 server on the DGX"
curl -s -m 10 $URL/models | grep -q "\"$MODEL\"" || fail "$MODEL not served at $URL"

log "2/8 generation (phase 1, seed 9000, 135 jobs, smoke tests on the CPU)"
cd ~/nn-gpt-exp5 || fail "worktree"
CUDA_VISIBLE_DEVICES="" python -m ab.gpt.util.knowledge.exp5.edit_fewshot --set ~/exp7_runs/set_exp7.csv --seed 9000 \
  --vllm_url $URL --vllm_model $MODEL --out ~/exp8_runs --name discovery > ~/exp8_runs/discovery.log 2>&1 \
  || fail "generation (see ~/exp8_runs/discovery.log)"
grep "^\[exp5\] done" ~/exp8_runs/discovery.log

log "3/8 wait for Exp 7 to finish (its training uses the GPU)"
until grep -q "EXP 7 DONE\|FAILED" ~/exp7_run.log 2>/dev/null; do sleep 600; done
grep -q "EXP 7 DONE" ~/exp7_run.log || fail "Exp 7 failed; Exp 8 training not started"
log "Exp 7 finished"

log "4/8 lock generation, build originals"
chmod -R a-w ~/exp8_runs/discovery && manifest exp8_runs/discovery gen
python ~/thesis_evidence/make_originals.py ~/exp8_runs/discovery ~/exp8_runs/discovery_originals || fail "make_originals"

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
