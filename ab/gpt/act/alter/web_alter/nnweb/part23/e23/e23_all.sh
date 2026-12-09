#!/bin/bash
# E23 (Plan B) runner on .56 (protocol E23_protocol.md): web-quoted from-scratch designs for the NN Dataset. Rounds of
# 20 proposals (e23_gen.py, web only, live search + verified quotes, endpoint guard < 2 requests), each round screened
# for 1 epoch together with the base (2 trainings) in one session. Up to 20 rounds; stops early after a round if
# ROOT/STOP exists. Logs: counts only. Usage: { nohup bash /home/shah/e23/e23_all.sh > ROOT/all.log 2>&1 < /dev/null & }
set -u
ROOT=~/E23_qwen38_web-quoted-designs_from-scratch_1epoch; X=~/e23; BAR=$ROOT/bar; S=~/e15
log() { echo "[$(date '+%F %T')] $*"; }
stop() { log "STOPPED: $*"; exit 1; }
[ "$(md5sum $BAR/new_nn.py | cut -c1-8)" = 2d3b5b81 ] || stop "base md5 (step3)"
curl -s -m 10 http://localhost:8007/health | grep -q ok || stop "sch not running on .56"
mkdir -p $ROOT/empty/synth_nn
for R in $(seq 1 20); do
  [ -e $ROOT/STOP ] && { log "STOP file found, stopping before round $R"; break; }
  E=$ROOT/r$R; [ -e $E ] && stop "round $R exists"; mkdir -p $E
  H=""
  if [ $R -gt 1 ]; then
    prev=""; for i in $(seq 1 $((R - 1))); do prev="$prev $ROOT/r$i/screen"; done
    python3 $X/e23_steps.py history web $E/history.json $prev > /dev/null || stop "history"
    H="--history $E/history.json"
  fi
  ( cd ~/nn-gpt && source .venv/bin/activate && export PYTHONPATH=~/nn-gpt && python $X/e23_gen.py web $R $BAR $E/gen \
    $((90000 + 1000 * R)) --sigs $S/dataset_sigs.npz $H > $E/gen.log 2>&1 ) || stop "generation r$R (see gen.log)"
  log "r$R $(tail -1 $E/gen.log)"
  python3 $X/e23_steps.py screen $E/screen $BAR $E/gen $ROOT/empty > /dev/null || stop "screen setup r$R"
  ( cd ~/nn-gpt && source .venv/bin/activate && python /home/shah/e13/retrain_exp_e14.py --out $E/screen --epochs 1 \
    > $E/screen.log 2>&1 ) || stop "screen training r$R"
  log "r$R screened: $(find $E/screen -name eval_info.json | wc -l) results, $(find $E/screen -name error.txt | wc -l) errors"
done
log "E23 finished ($(find $ROOT -path "*screen/web/*" -name eval_info.json | wc -l) trained designs)"
