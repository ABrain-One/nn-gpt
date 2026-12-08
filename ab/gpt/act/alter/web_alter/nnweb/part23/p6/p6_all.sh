#!/bin/bash
# P6 runner for one chain (protocol P6_protocol.md): base = P5 forced cand_1 (~/p6/base_p5f_cand1.py), 4 rounds
# (p6_round.sh), selection of the 2 best by screen; verification record + base + cand_1 + cand_2, 10 trainings each
# (p6_select.py); p6_decide.py (accepted if the best candidate beats the RECORD, Welch 95% lower bound > 0); if accepted,
# P6c (fresh session, record vs accepted, 10 + 10). Report once at the end. Log: counts and ACCEPTED / NOT ACCEPTED.
# Usage: chain A on .56, chain B on .57:  nohup bash ~/p6/p6_all.sh A > ~/p6/all_A.log 2>&1 < /dev/null &
set -u
CH=$1; X=~/p6; ROOT=~/P6_refine-P5cand1_chain${CH}_1epoch; E=$ROOT/g1; BAR=$E/bar; REC=$E/recdir; ACC=0.9676
DF=$(cat $X/dataframe_path.txt)
log() { echo "[$(date '+%F %T')] $*"; }
stop() { log "STOPPED: $*"; exit 1; }
[ "$(md5sum $X/record_97.py | cut -c1-8)" = "37e8bbd4" ] || stop "record md5"
[ "$(md5sum $X/base_p5f_cand1.py | cut -c1-8)" = "$(cat $X/base_md5.txt)" ] || stop "base md5"
[ -e $ROOT ] && stop "$ROOT exists"
mkdir -p $BAR $REC $ROOT/lib
( cd ~/nn-gpt && source .venv/bin/activate && python $X/p1_library.py $ROOT/lib ) || stop "library"
S='{"lr": 0.01, "batch": 32, "momentum": 0.9, "dropout": 0.2, "transform": "norm_256_flip"}'
cp $X/base_p5f_cand1.py $BAR/new_nn.py && cp $DF $BAR/dataframe.df && echo "$S" > $BAR/prm_override.json \
  && echo "P6 base = P5 forced cand_1" > $BAR/prm_source.txt && echo $ACC > $BAR/base_acc.txt \
  && printf '%s\tthe dataset record\n' $X/record_97.py > $BAR/refs.txt || stop "bar"
cp $X/record_97.py $REC/new_nn.py && cp $DF $REC/dataframe.df && echo "$S" > $REC/prm_override.json \
  && echo "record" > $REC/prm_source.txt || stop "record dir"
log "P6 start, chain $CH, base $(md5sum $BAR/new_nn.py | cut -c1-8), scripts $(cd $X && md5sum p6_gen.py p6_round.sh p6_all.sh p6_select.py p6_decide.py | cut -c1-8 | tr '\n' ' ')"
for R in 1 2 3 4; do
  bash $X/p6_round.sh $CH $R > $E/round$R.log 2>&1 || stop "round $R failed (see round$R.log)"
  log "$(tail -1 $E/round$R.log | cut -c23-)"
done
python3 $X/p6_select.py $E $BAR $REC || stop "selection"
bash $X/p1_waitmem.sh || stop "GPU memory"
log "verification start"
( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $E/verify --epochs 1 --wait_gpu_mib 4000 \
    > $E/verify.log 2>&1 ) || stop "verification"
log "verification: $(find $E/verify -name eval_info.json | wc -l)/40 trained, $(find $E/verify -name error.txt | wc -l) errors"
dec=$(python3 $X/p6_decide.py $E) || stop "decision"
log "$dec"
if [ "$dec" = "ACCEPTED" ]; then
  python3 $X/p6c_setup.py $E/decision.json $ROOT/P6c $X/record_97.py $DF || stop "P6c setup"
  bash $X/p1_waitmem.sh || stop "GPU memory"
  log "P6c start (fresh session)"
  ( cd ~/nn-gpt && source .venv/bin/activate && python $X/retrain_exp_e14.py --out $ROOT/P6c --epochs 1 --wait_gpu_mib 4000 \
      > $ROOT/P6c.log 2>&1 ) || stop "P6c"
  log "P6c: $(find $ROOT/P6c -name eval_info.json | wc -l)/20 trained, $(find $ROOT/P6c -name error.txt | wc -l) errors"
fi
python3 $X/p6_report.py $ROOT $X/record_97.py > $ROOT/report.txt 2>&1 || stop "report"
log "P6 chain $CH finished; report written once (report.txt)"
