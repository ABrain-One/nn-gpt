#!/bin/bash
# E21 runner on .58 (protocol E21_protocol.md): pretrained record, two arms (web evidence / no web) choose backbone pairs
# and fine-tuning settings for the record's fixed connector. 2 rounds of 10 proposals per arm, each screened for 2
# epochs with the record in one session, ranked by the lab's predictor; rescreen of the top 3 per arm; finals; 50-epoch
# verification on .58 (record, web_final, noweb_final, 3 trainings each). The .56 verification is started separately.
# Logs: counts and steps only (no accuracies). Usage: { nohup bash /home/shah/e21/e21_all.sh > ROOT/all.log 2>&1 < /dev/null & }
set -u
ROOT=~/E21_qwen38_pretrained-backbones_web-vs-noweb; X=~/e21; BAR=$ROOT/bar
URL=http://132.187.14.67:30005/v1; M=qwen38-27b
log() { echo "[$(date '+%F %T')] $*"; }
stop() { log "STOPPED: $*"; exit 1; }
train() {  # $1 folder, $2 epochs, $3 log
  bash ~/p1/p1_waitmem.sh 20000 >> $3 2>&1 || return 1
  ( cd ~/nn-gpt && source .venv/bin/activate && NNGPT_NNEVAL_REQUEST_TIMEOUT_SECONDS=86400 \
    python /home/shah/e13/retrain_exp_e14.py --out $1 --epochs $2 --wait_gpu_mib 4000 >> $3 2>&1 )
}
predict() {  # $1 session folder, $2 csv
  ( cd ~/nn-gpt && source .venv/bin/activate && export PYTHONPATH=~/nn-gpt && python $X/e21_predict.py $1 $2 > ${2%.csv}.log 2>&1 )
}
[ "$(md5sum $BAR/new_nn.py | cut -c1-8)" = 37e8bbd4 ] || stop "record md5"
[ -f $ROOT/catalog.json ] && [ -f $ROOT/evidence.json ] || stop "catalog or evidence missing"
for R in 1 2; do
  E=$ROOT/r$R; [ -e $E ] && stop "round $R exists"; mkdir -p $E
  curl -s -m 10 $URL/models | grep -q "\"$M\"" || stop "$M not served"
  seed=$((70000 + 100 * R)); HW=""; HN=""
  if [ $R -gt 1 ]; then
    python3 $X/e21_steps.py history web $E/history_web.json $ROOT/r1/pred.csv > /dev/null || stop "history web"
    python3 $X/e21_steps.py history noweb $E/history_noweb.json $ROOT/r1/pred.csv > /dev/null || stop "history noweb"
    HW="--history $E/history_web.json"; HN="--history $E/history_noweb.json"
  fi
  if [ $R = 1 ]; then ARMS="web noweb"; else ARMS="noweb web"; fi
  for a in $ARMS; do
    if [ $a = web ]; then EXTRA="--evidence $ROOT/evidence.json $HW"; else EXTRA="$HN"; fi
    python3 $X/e21_gen.py $a $R $ROOT/catalog.json $BAR $E/gen_$a $seed $EXTRA > $E/gen_$a.log 2>&1 || stop "generation $a r$R"
    log "r$R $(tail -1 $E/gen_$a.log)"
  done
  python3 $X/e21_steps.py screen $E/screen $BAR $E/gen_web $E/gen_noweb > /dev/null || stop "screen setup r$R"
  log "r$R screening ($(find $E/screen -name new_nn.py | wc -l) trainings, 2 epochs)"
  train $E/screen 2 $E/screen.log || stop "screen training r$R"
  log "r$R screened: $(find $E/screen -name training_summary.json | wc -l) with history, $(find $E/screen -name error.txt | wc -l) errors"
  predict $E/screen $E/pred.csv || stop "predict r$R"
  log "r$R $(tail -1 $E/pred.log)"
done
python3 $X/e21_steps.py rescreen $ROOT $ROOT/rescreen $BAR > /dev/null || stop "rescreen setup"
log "rescreen ($(find $ROOT/rescreen -name new_nn.py | wc -l) trainings, 2 epochs)"
train $ROOT/rescreen 2 $ROOT/rescreen.log || stop "rescreen training"
predict $ROOT/rescreen $ROOT/rescreen/pred.csv || stop "predict rescreen"
log "rescreen: $(tail -1 $ROOT/rescreen/pred.log)"
python3 $X/e21_steps.py final $ROOT || stop "final"
log "$(python3 -c "import json; f=json.load(open('$ROOT/finals.json'))['finals']; print('finals:', ', '.join(a + (' chosen' if v else ' none') for a, v in f.items()))")"
python3 $X/e21_steps.py verify $ROOT $ROOT/verify_58 $BAR 3 > /dev/null || stop "verify setup"
log "verification on .58 start ($(find $ROOT/verify_58 -name new_nn.py | wc -l) trainings, 50 epochs)"
train $ROOT/verify_58 50 $ROOT/verify_58.log || stop "verification .58"
log "verification on .58: $(find $ROOT/verify_58 -name training_summary.json | wc -l) with history, $(find $ROOT/verify_58 -name error.txt | wc -l) errors"
log "E21 .58 part finished"
