#!/bin/bash
# E24 runner on .58 (protocol E24_protocol.md): the LLM as a researcher redesigns the FINE-TUNING RECIPE (train_setup,
# learn) of the record; the architecture stays fixed. 2 rounds; per round 20 proposals per arm (web: live search +
# verified quotes; noweb), generated side by side (one LLM request at a time per arm = 2 in total), then the record (2)
# and every valid proposal screened for 2 epochs in one interleaved session. Rescreen (top 3 per arm, 2 more each,
# 2 epochs), verification (top 1 per arm, 4 each, with the record, 10 epochs), decision (e18_decide.py, unchanged),
# E24c if accepted (record and the candidate, 4 each, 10 epochs, fresh session). Logs: counts and decision words only.
# Usage: { nohup bash /home/shah/e24/e24_all.sh > ~/E24_qwen38_recipe-researcher_web-vs-noweb/all.log 2>&1 < /dev/null & }
set -u
ROOT=~/E24_qwen38_recipe-researcher_web-vs-noweb; X=~/e24; BAR=$ROOT/bar
URL=http://132.187.14.67:30005/v1; M=qwen38-27b
export NNGPT_NNEVAL_REQUEST_TIMEOUT_SECONDS=86400
log() { echo "[$(date '+%F %T')] $*"; }
stop() { log "STOPPED: $*"; exit 1; }
train() {  # $1 folder, $2 log, $3 epochs
  bash ~/p1/p1_waitmem.sh 20000 >> $2 2>&1 || return 1
  ( cd ~/nn-gpt && source .venv/bin/activate && python /home/shah/e13/retrain_exp_e14.py --out $1 --epochs $3 \
    --wait_gpu_mib 4000 >> $2 2>&1 )
}
gen() {  # $1 arm, $2 round, $3 out, $4 seed, $5 history arg
  ( cd ~/nn-gpt && source .venv/bin/activate && export PYTHONPATH=~/nn-gpt && python $X/e24_gen.py $1 $2 $BAR $3 $4 $5 \
    > $3.log 2>&1 )
}
res() { echo "$(find $1 -name eval_info.json | wc -l) results, $(find $1 -name error.txt | wc -l) errors"; }
[ "$(md5sum $BAR/new_nn.py | cut -c1-8)" = 37e8bbd4 ] || stop "record md5"
[ "$(md5sum ~/p1/e18_decide.py | cut -c1-8)" = 70f6bd26 ] || stop "e18_decide md5"
curl -s -m 10 http://localhost:8007/health | grep -q ok || stop "sch not running on .58"
for R in 1 2; do
  E=$ROOT/r$R; [ -e $E ] && stop "round $R exists"; mkdir -p $E
  curl -s -m 10 $URL/models | grep -q "\"$M\"" || stop "$M not served"
  HW=""; HN=""
  if [ $R -gt 1 ]; then
    python3 $X/e24_steps.py history web $E/history_web.json $ROOT/r1/screen > /dev/null || stop "history web"
    python3 $X/e24_steps.py history noweb $E/history_noweb.json $ROOT/r1/screen > /dev/null || stop "history noweb"
    HW="--history $E/history_web.json"; HN="--history $E/history_noweb.json"
  fi
  seed=$((95000 + 1000 * R))
  log "r$R generation (web and noweb side by side, seed $seed)"
  gen web $R $E/gen_web $seed "$HW" & pw=$!
  gen noweb $R $E/gen_noweb $seed "$HN" & pn=$!
  wait $pw || stop "generation web r$R (see gen_web.log)"
  wait $pn || stop "generation noweb r$R (see gen_noweb.log)"
  log "r$R $(tail -1 $E/gen_web.log); $(tail -1 $E/gen_noweb.log)"
  python3 $X/e24_steps.py screen $E/screen $BAR $E/gen_web $E/gen_noweb > /dev/null || stop "screen setup r$R"
  log "r$R screening ($(find $E/screen -name new_nn.py | wc -l) trainings, 2 epochs)"
  train $E/screen $E/screen.log 2 || stop "screen training r$R"
  log "r$R screened: $(res $E/screen)"
done
python3 $X/e24_steps.py rescreen $ROOT $ROOT/rescreen $BAR > /dev/null || stop "rescreen setup"
log "rescreen ($(find $ROOT/rescreen -name new_nn.py | wc -l) trainings, 2 epochs)"
train $ROOT/rescreen $ROOT/rescreen.log 2 || stop "rescreen training"
log "rescreen: $(res $ROOT/rescreen)"
python3 $X/e24_steps.py select $ROOT $ROOT/verify $BAR > /dev/null || stop "select"
log "verification start ($(find $ROOT/verify -name new_nn.py | wc -l) trainings, 10 epochs)"
train $ROOT/verify $ROOT/verify.log 10 || stop "verification"
log "verification: $(res $ROOT/verify)"
dec=$(python3 ~/p1/e18_decide.py $ROOT) || stop "decision"
log "E24 $dec"
if [ "$dec" = ACCEPTED ]; then
  python3 $X/e24_steps.py confirm $ROOT $ROOT/E24c $BAR > /dev/null || stop "E24c setup"
  log "E24c start (8 trainings, 10 epochs, fresh session)"
  train $ROOT/E24c $ROOT/E24c.log 10 || stop "E24c"
  log "E24c: $(res $ROOT/E24c)"
fi
log "E24 finished"
