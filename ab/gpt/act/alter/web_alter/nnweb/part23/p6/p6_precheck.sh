#!/bin/bash
# P6 pre-check for one chain (no training): files and md5, base, GPU, LLM endpoint, edit_fewshot version, protected
# check, gate self-test, ONE live proposal (thinking off, as in the run). Writes base_md5.txt and dataframe_path.txt.
# Usage: bash ~/p6/p6_precheck.sh A  (on .56)  |  bash ~/p6/p6_precheck.sh B  (on .57)
set -u
CH=$1; X=~/p6; ok=1; say() { echo "[precheck $CH] $*"; }
ROOT=~/P6_refine-P5cand1_chain${CH}_1epoch; [ -e $ROOT ] && { say "$ROOT exists"; ok=0; }
[ -f $X/base_p5f_cand1.py ] || { say "MISSING base_p5f_cand1.py"; exit 1; }
md5sum $X/base_p5f_cand1.py | cut -c1-8 > $X/base_md5.txt
say "host $(hostname); base md5 $(cat $X/base_md5.txt); bundle md5: $(cd $X && md5sum p6_gen.py p6_round.sh p6_all.sh p6_select.py p6_decide.py p6_report.py p6c_setup.py p5_sim.py p2_gen.py p2_prm.py p1_library.py e15_parents.py e15_screen_setup.py e15_mh.py retrain_exp_e14.py p1_waitmem.sh record_97.py | cut -c1-8 | tr '\n' ' ')"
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
python - <<'PY' || ok=0
from pathlib import Path
from ab.gpt.util.knowledge.exp5 import edit_fewshot as ef
b = (Path.home() / "p6/base_p5f_cand1.py").read_text()
r = (Path.home() / "p6/record_97.py").read_text()
assert ef.protected_dump(b) == ef.protected_dump(r), "base training functions differ from the record's"
train = b.replace("momentum=prm['momentum']", "momentum=prm['momentum'], weight_decay=1e-4")
print(f"[precheck] base has the record's training functions; training change {'rejected' if not ef.apply_answer(b, '<nn>' + chr(10) + train + chr(10) + '</nn>')[0] else 'ACCEPTED'}")
PY
T=/tmp/p6pre_$CH; rm -rf $T; mkdir -p $T
( cd ~/nn-gpt && python $X/p1_library.py $T/lib > /dev/null ) || { say "library failed"; ok=0; }
printf '%s\tthe dataset record\n' $X/record_97.py > $T/refs.txt
timeout 1200 python $X/p6_gen.py --record $X/record_97.py --sigs ~/e15/dataset_sigs.npz --base $X/base_p5f_cand1.py --base_acc 0.9676 \
  --refs $T/refs.txt --extra_info /dev/null --set $T/lib/set_p1.csv --selftest $X/base_p5f_cand1.py,$X/record_97.py,$X/p1_selftest_design.py 2>&1 | grep '\[p6 selftest' || { say "self-test failed"; ok=0; }
say "live test: one proposal (thinking off, a few minutes)"
timeout 1800 python $X/p6_gen.py --record $X/record_97.py --sigs ~/e15/dataset_sigs.npz --base $X/base_p5f_cand1.py --base_acc 0.9676 \
  --refs $T/refs.txt --set $T/lib/set_p1.csv --extra_info $T/lib/extra_library.json --target_epochs 1 --max_new_tokens 8192 \
  --workers 1 --vllm_url http://132.187.14.67:30005/v1 --vllm_model qwen38-27b --samples 1 --seed 69999 --out $T/gen --name live \
  > $T/live.log 2>&1; tail -2 $T/live.log | sed 's/^/[precheck live] /'
python - $T/gen/live <<'PY' || ok=0
import json, sys
from pathlib import Path
d = next(Path(sys.argv[1]).glob("*/B0"))
a = json.loads((d / "attempts.json").read_text())
print(f"[precheck live] folder {d.parent.name}; stages {[(x['stage'], x.get('ok'), x.get('jacc_record'), x.get('jacc_base'), x.get('params')) for x in a]}")
assert any(x["stage"] == "smoke" for x in a), "no usable answer"
PY
[ $ok = 1 ] && say "ALL OK" || say "NOT OK (see above)"
