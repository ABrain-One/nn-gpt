#!/bin/bash
# E22 runner on .58 (protocol E22_protocol.md): the LLM as a researcher redesigns the fusion of the record's two
# pretrained backbones. 3 rounds; per round 20 proposals per arm (web: live search + verified quotes; noweb), generated
# side by side (one LLM request at a time per arm = 2 in total), then the record (2) and every valid proposal screened
# for 1 epoch in one interleaved session. Then rescreen (top 3 per arm, 2 more each), verification (top 2 per arm,
# 10 each, with the record), decision (e18_decide.py, unchanged). Logs: counts and the decision word only.
# Usage: { nohup bash /home/shah/e22/e22_all.sh > ~/E22_qwen38_fusion-researcher_web-vs-noweb_1epoch/all.log 2>&1 < /dev/null & }
set -u
ROOT=~/E22_qwen38_fusion-researcher_web-vs-noweb_1epoch; X=~/e22; BAR=$ROOT/bar
URL=http://132.187.14.67:30005/v1; M=qwen38-27b
log() { echo "[$(date '+%F %T')] $*"; }
stop() { log "STOPPED: $*"; exit 1; }
train() {  # $1 folder, $2 log
  bash ~/p1/p1_waitmem.sh 20000 >> $2 2>&1 || return 1
  ( cd ~/nn-gpt && source .venv/bin/activate && python /home/shah/e13/retrain_exp_e14.py --out $1 --epochs 1 \
    --wait_gpu_mib 4000 >> $2 2>&1 )
}
gen() {  # $1 arm, $2 round, $3 out, $4 seed, $5 history arg
  ( cd ~/nn-gpt && source .venv/bin/activate && export PYTHONPATH=~/nn-gpt && python $X/e22_gen.py $1 $2 $BAR $3 $4 $5 \
    > $3.log 2>&1 )
}
[ "$(md5sum $BAR/new_nn.py | cut -c1-8)" = 37e8bbd4 ] || stop "record md5"
[ "$(md5sum ~/p1/e18_decide.py | cut -c1-8)" = 70f6bd26 ] || stop "e18_decide md5"
curl -s -m 10 http://localhost:8007/health | grep -q ok || stop "sch not running on .58"
for R in 1 2 3; do
  E=$ROOT/r$R; [ -e $E ] && stop "round $R exists"; mkdir -p $E
  curl -s -m 10 $URL/models | grep -q "\"$M\"" || stop "$M not served"
  HW=""; HN=""
  if [ $R -gt 1 ]; then
    prev=""; for i in $(seq 1 $((R - 1))); do prev="$prev $ROOT/r$i/screen"; done
    python3 $X/e22_steps.py history web $E/history_web.json $prev > /dev/null || stop "history web"
    python3 $X/e22_steps.py history noweb $E/history_noweb.json $prev > /dev/null || stop "history noweb"
    HW="--history $E/history_web.json"; HN="--history $E/history_noweb.json"
  fi
  seed=$((80000 + 1000 * R))
  log "r$R generation (web and noweb side by side, seed $seed)"
  gen web $R $E/gen_web $seed "$HW" & pw=$!
  gen noweb $R $E/gen_noweb $seed "$HN" & pn=$!
  wait $pw || stop "generation web r$R (see gen_web.log)"
  wait $pn || stop "generation noweb r$R (see gen_noweb.log)"
  log "r$R $(tail -1 $E/gen_web.log); $(tail -1 $E/gen_noweb.log)"
  python3 $X/e22_steps.py screen $E/screen $BAR $E/gen_web $E/gen_noweb > /dev/null || stop "screen setup r$R"
  log "r$R screening ($(find $E/screen -name new_nn.py | wc -l) trainings, 1 epoch)"
  train $E/screen $E/screen.log || stop "screen training r$R"
  log "r$R screened: $(find $E/screen -name eval_info.json | wc -l) results, $(find $E/screen -name error.txt | wc -l) errors"
done
python3 $X/e22_steps.py rescreen $ROOT $ROOT/rescreen $BAR > /dev/null || stop "rescreen setup"
log "rescreen ($(find $ROOT/rescreen -name new_nn.py | wc -l) trainings)"
train $ROOT/rescreen $ROOT/rescreen.log || stop "rescreen training"
log "rescreen: $(find $ROOT/rescreen -name eval_info.json | wc -l) results, $(find $ROOT/rescreen -name error.txt | wc -l) errors"
python3 $X/e22_steps.py select $ROOT $ROOT/verify $BAR > /dev/null || stop "select"
log "verification start ($(find $ROOT/verify -name new_nn.py | wc -l) trainings)"
train $ROOT/verify $ROOT/verify.log || stop "verification"
log "verification: $(find $ROOT/verify -name eval_info.json | wc -l) results, $(find $ROOT/verify -name error.txt | wc -l) errors"
dec=$(python3 ~/p1/e18_decide.py $ROOT) || stop "decision"
log "E22 $dec"
log "E22 finished"
