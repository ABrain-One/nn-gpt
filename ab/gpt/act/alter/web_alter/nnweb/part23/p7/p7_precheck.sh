#!/bin/bash
# P7 pre-check for one machine (no training): files and md5, GPU, LLM, edit_fewshot version, protected check, band-gate
# self-test for both bands, ONE live proposal for the first band (thinking off). Writes dataframe_path.txt.
# Usage: .56: bash ~/p7/p7_precheck.sh L1 L3   |   .57: bash ~/p7/p7_precheck.sh L2 L4
set -u
B1=$1; B2=$2; X=~/p7; ok=1; say() { echo "[precheck $B1 $B2] $*"; }
for b in $B1 $B2; do [ -e ~/P7_ladder_1epoch/$b ] && { say "~/P7_ladder_1epoch/$b exists"; ok=0; }; done
say "host $(hostname); bundle md5: $(cd $X && md5sum p7_gen.py p7_round.sh p7_machine.sh p7_select.py p7_decide.py p7c_setup.py p7_arm_summary.py p7_ladder.py p5_sim.py p2_gen.py p2_prm.py p1_library.py e15_parents.py e15_screen_setup.py e15_mh.py retrain_exp_e14.py p1_waitmem.sh record_97.py | cut -c1-8 | tr '\n' ' ')"
for f in ~/e15/dataset_sigs.npz ~/nn-gpt/.venv/bin/activate ~/nn-gpt-exp5/ab/gpt/util/knowledge/exp5/edit_fewshot.py; do
  [ -e $f ] || { say "MISSING $f"; ok=0; }; done
EFM=$(md5sum ~/nn-gpt-exp5/ab/gpt/util/knowledge/exp5/edit_fewshot.py | cut -c1-8)
[ "$EFM" = "5f5bd76e" ] && say "edit_fewshot.py 5f5bd76e ok" || { say "edit_fewshot.py is $EFM, expected 5f5bd76e"; ok=0; }
DF=""; for f in ~/E14_gate1_record-vs-top5_1epoch/record/synth_nn/B0/dataframe.df ~/p4/dataframe.df ~/p3/dataframe.df; do
  [ -f $f ] && { DF=$f; break; }; done
[ -n "$DF" ] && { echo $DF > $X/dataframe_path.txt; say "dataframe $DF $(md5sum $DF | cut -c1-8)"; } || { say "no dataframe.df"; ok=0; }
say "GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader)"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | while read l; do say "  process $l $(ps -o user= -p ${l%%,*} 2>/dev/null)"; done
pgrep -af '^python .*retrain_exp_e1[4]' && { say "another retrain is running"; ok=0; }
curl -s -m 10 http://132.187.14.67:30005/v1/models | grep -q '"qwen38-27b"' && say "LLM qwen38-27b served" || { say "LLM NOT reachable"; ok=0; }
source ~/nn-gpt/.venv/bin/activate
cd ~/nn-gpt-exp5 && export PYTHONPATH=~/nn-gpt-exp5
T=/tmp/p7pre_$B1; rm -rf $T; mkdir -p $T
( cd ~/nn-gpt && python $X/p1_library.py $T/lib > /dev/null ) || { say "library failed"; ok=0; }
for b in $B1 $B2; do
  timeout 1200 python $X/p7_gen.py --band $b --sigs ~/e15/dataset_sigs.npz --base $X/record_97.py --base_acc 0.9681 \
    --extra_info /dev/null --set $T/lib/set_p1.csv --selftest $X/record_97.py,$X/p1_selftest_design.py 2>&1 | grep '\[p7 selftest' || { say "self-test $b failed"; ok=0; }
done
say "live test: one proposal, band $B1 (a few minutes)"
timeout 1800 python $X/p7_gen.py --band $B1 --sigs ~/e15/dataset_sigs.npz --base $X/record_97.py --base_acc 0.9681 \
  --refs /dev/null --set $T/lib/set_p1.csv --extra_info $T/lib/extra_library.json --target_epochs 1 --max_new_tokens 8192 \
  --workers 1 --vllm_url http://132.187.14.67:30005/v1 --vllm_model qwen38-27b --samples 1 --seed 79999 --out $T/gen --name live \
  > $T/live.log 2>&1; tail -2 $T/live.log | sed 's/^/[precheck live] /'
python - $T/gen/live <<'PY' || ok=0
import json, sys
from pathlib import Path
ds = [d for sub in ("synth_nn", "failed") for d in Path(sys.argv[1]).glob(f"{sub}/B0")]
a = json.loads((ds[0] / "attempts.json").read_text())
print(f"[precheck live] folder {ds[0].parent.name}; stages {[(x['stage'], x.get('ok'), x.get('jacc_record'), x.get('params'), str(x.get('error', ''))[:80]) for x in a]}")
assert any(x["stage"] == "smoke" for x in a), "no usable answer"
PY
[ $ok = 1 ] && say "ALL OK" || say "NOT OK (see above)"
