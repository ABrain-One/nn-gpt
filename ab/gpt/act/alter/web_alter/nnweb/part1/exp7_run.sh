#!/bin/bash
# Exp 7, the whole loop in one chain without manual steps (pre-registered 31 Oct). Stops at the first error.
# Start on .57:  nohup bash ~/thesis_evidence/exp7_run.sh > ~/exp7_run.log 2>&1 &
# Progress:      tail -n 5 ~/exp7_run.log
set -u
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAILED: $*"; exit 1; }
gpu() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
manifest() { (cd ~ && find "$1" -type f | sort | xargs md5sum > ~/manifest_exp7_$2.md5) && log "manifest $2: $(wc -l < ~/manifest_exp7_$2.md5) files"; }
for d in ~/exp7_runs/discovery ~/exp7_d ~/exp7_v ~/exp7_runs/candidates.json; do [ -e "$d" ] && fail "$d exists"; done
[ -f ~/exp7_runs/set_exp7.csv ] || fail "set_exp7.csv missing"
source ~/nn-gpt/.venv/bin/activate || fail "venv"

log "1/8 Qwen server"
[ "$(gpu)" -lt 1500 ] || fail "GPU busy ($(gpu) MiB used)"
nohup ~/venv_vllm/bin/vllm serve btbtyler09/Qwen3.6-27B-GPTQ-4bit --quantization gptq_marlin \
  --served-model-name qwen3.6-27b --host 127.0.0.1 --port 8001 --max-model-len 16384 --max-num-seqs 3 \
  --kv-cache-dtype fp8 --gpu-memory-utilization 0.88 --enforce-eager \
  --limit-mm-per-prompt '{"image":0,"video":0}' > ~/vllm_qwen_exp7.log 2>&1 &
for i in $(seq 1 90); do curl -s -m 5 http://127.0.0.1:8001/v1/models | grep -q qwen3.6-27b && break; sleep 10; done
curl -s -m 5 http://127.0.0.1:8001/v1/models | grep -q qwen3.6-27b || fail "server did not start (see ~/vllm_qwen_exp7.log)"
log "server ready"

log "2/8 generation (phase 1, seed 9000, 135 jobs)"
cd ~/nn-gpt-exp5 || fail "worktree"
python -m ab.gpt.util.knowledge.exp5.edit_fewshot --set ~/exp7_runs/set_exp7.csv --seed 9000 --out ~/exp7_runs \
  --name discovery > ~/exp7_runs/discovery.log 2>&1 || fail "generation (see ~/exp7_runs/discovery.log)"
grep "^\[exp5\] done" ~/exp7_runs/discovery.log

log "3/8 stop server"
pkill -f "vllm serve"
for i in $(seq 1 30); do [ "$(gpu)" -lt 1500 ] && break; sleep 5; done
[ "$(gpu)" -lt 1500 ] || fail "GPU not freed"

log "4/8 lock generation, build originals"
chmod -R a-w ~/exp7_runs/discovery && manifest exp7_runs/discovery gen
python ~/thesis_evidence/make_originals.py ~/exp7_runs/discovery ~/exp7_runs/discovery_originals || fail "make_originals"

log "5/8 phase 1 training"
cd ~/nn-gpt || fail "nn-gpt"
python ~/thesis_evidence/retrain_exp.py --out ~/exp7_d --epochs 2 --samples 5 --run qwen=$HOME/exp7_runs/discovery \
  --originals $HOME/exp7_runs/discovery_originals > ~/exp7_train_d.log 2>&1 || fail "phase 1 training"
tail -n 1 ~/exp7_train_d.log
chmod -R a-w ~/exp7_d && manifest exp7_d train_d

log "6/8 selection"
python ~/thesis_evidence/exp7_select.py ~/exp7_d ~/exp7_runs > ~/exp7_select.txt 2>&1 || fail "selection (see ~/exp7_select.txt)"
head -n 1 ~/exp7_select.txt
chmod -R a-w ~/exp7_runs/verify_candidates ~/exp7_runs/verify_originals ~/exp7_runs/candidates.json

log "7/8 phase 2 training"
python ~/thesis_evidence/retrain_exp.py --out ~/exp7_v --epochs 2 --run candidates=$HOME/exp7_runs/verify_candidates \
  --originals $HOME/exp7_runs/verify_originals > ~/exp7_train_v.log 2>&1 || fail "phase 2 training"
tail -n 1 ~/exp7_train_v.log
chmod -R a-w ~/exp7_v && manifest exp7_v train_v

log "8/8 report"
python ~/thesis_evidence/exp7_report.py ~/exp7_d ~/exp7_v ~/exp7_runs/candidates.json > ~/exp7_report.txt 2>&1 \
  || fail "report (see ~/exp7_report.txt)"
cp ~/exp7_report.txt ~/exp7_select.txt ~/thesis_evidence/
log "EXP 7 DONE: ~/exp7_report.txt"
