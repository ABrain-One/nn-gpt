#!/bin/bash
# P5 pre-check for one arm (no training): files and md5, GPU, LLM endpoint and context, edit_fewshot version, protected
# check, essential gate self-test, and ONE live proposal with thinking (reasoning must be saved). ~10 minutes.
# Usage: bash ~/p5/p5_precheck.sh forced   (on .57)   |   bash ~/p5/p5_precheck.sh plain   (on .56)
set -u
ARM=$1; X=~/p5; ok=1; say() { echo "[precheck $ARM] $*"; }
case $ARM in forced) echo ~/P5_forced-essential-change_qwen38-thinking_1epoch > $X/root_forced.txt ;;
             plain) echo ~/P5_plain-improve_qwen38-thinking_1epoch > $X/root_plain.txt ;; *) say "arm?"; exit 1 ;; esac
ROOT=$(cat $X/root_$ARM.txt); [ -e $ROOT ] && { say "$ROOT exists"; ok=0; }
say "host $(hostname); bundle md5: $(cd $X && md5sum p5_gen.py p5_sim.py p5_round.sh p5_all.sh p5_report.py p5c_setup.py p2_gen.py p2_prm.py p1_library.py e18_select.py e18_decide.py e15_parents.py e15_screen_setup.py e15_mh.py retrain_exp_e14.py p1_waitmem.sh record_97.py | cut -c1-8 | tr '\n' ' ')"
for f in ~/e15/dataset_sigs.npz ~/nn-gpt/.venv/bin/activate ~/nn-gpt-exp5/ab/gpt/util/knowledge/exp5/edit_fewshot.py; do
  [ -e $f ] || { say "MISSING $f"; ok=0; }; done
EFM=$(md5sum ~/nn-gpt-exp5/ab/gpt/util/knowledge/exp5/edit_fewshot.py | cut -c1-8)
[ "$EFM" = "5f5bd76e" ] && say "edit_fewshot.py 5f5bd76e ok" || { say "edit_fewshot.py is $EFM, expected 5f5bd76e"; ok=0; }
[ -e ~/e15/e15_mh.py ] && say "~/e15/e15_mh.py $(md5sum ~/e15/e15_mh.py | cut -c1-8) (bundle 7817d645)"
DF=""; for f in ~/E14_gate1_record-vs-top5_1epoch/record/synth_nn/B0/dataframe.df ~/p4/dataframe.df ~/p3/dataframe.df; do
  [ -f $f ] && { DF=$f; break; }; done
[ -n "$DF" ] && { echo $DF > $X/dataframe_path.txt; say "dataframe $DF $(md5sum $DF | cut -c1-8)"; } || { say "no dataframe.df"; ok=0; }
say "GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader)"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | while read l; do say "  process $l $(ps -o user= -p ${l%%,*} 2>/dev/null)"; done
pgrep -af '^python .*retrain_exp_e1[4]' && { say "another retrain is running"; ok=0; }
M=$(curl -s -m 10 http://132.187.14.67:30005/v1/models)
echo "$M" | grep -q '"qwen38-27b"' && say "LLM qwen38-27b served, max_model_len $(echo "$M" | grep -o '"max_model_len":[0-9]*' | head -1)" || { say "LLM NOT reachable"; ok=0; }
source ~/nn-gpt/.venv/bin/activate
cd ~/nn-gpt-exp5 && export PYTHONPATH=~/nn-gpt-exp5
python - <<'PY' || ok=0
from pathlib import Path
from ab.gpt.util.knowledge.exp5 import edit_fewshot as ef
rec = (Path.home() / "p5/record_97.py").read_text()
arch = rec.replace('TorchVision("efficientnet_b1", in_channels=3)', 'TorchVision("efficientnet_b0", in_channels=3)')
train = rec.replace("momentum=prm['momentum']", "momentum=prm['momentum'], weight_decay=1e-4")
a, b = ef.apply_answer(rec, "<nn>\n" + arch + "\n</nn>")[0], ef.apply_answer(rec, "<nn>\n" + train + "\n</nn>")[0]
print(f"[precheck] protected check: architecture change {'accepted' if a else 'REJECTED'}, training change {'rejected' if not b else 'ACCEPTED'}")
assert a and not b
PY
T=/tmp/p5pre2_$ARM; rm -rf $T; mkdir -p $T
( cd ~/nn-gpt && python $X/p1_library.py $T/lib > /dev/null ) || { say "library failed"; ok=0; }
timeout 1200 python $X/p5_gen.py --arm $ARM --think 0 --sigs ~/e15/dataset_sigs.npz --base $X/record_97.py --base_acc 0.9681 \
  --extra_info /dev/null --set $T/lib/set_p1.csv --selftest $X/record_97.py,$X/p1_selftest_design.py 2>&1 | grep '\[p5 selftest' || { say "self-test failed"; ok=0; }
say "live test: one proposal, thinking off as in the run (a few minutes)"
timeout 1800 python $X/p5_gen.py --arm $ARM --think 0 --sigs ~/e15/dataset_sigs.npz --base $X/record_97.py --base_acc 0.9681 \
  --refs /dev/null --set $T/lib/set_p1.csv --extra_info $T/lib/extra_library.json --target_epochs 1 --max_new_tokens 8192 \
  --workers 1 --vllm_url http://132.187.14.67:30005/v1 --vllm_model qwen38-27b --samples 1 --seed 59999 --out $T/gen --name live2 \
  > $T/live.log 2>&1; tail -2 $T/live.log | sed 's/^/[precheck live] /'
python - $T/gen/live2 <<'PY' || ok=0
import json, sys
from pathlib import Path
d = next(Path(sys.argv[1]).glob("*/B0"))
t = json.loads((d / "transcript.json").read_text()); a = json.loads((d / "attempts.json").read_text())
print(f"[precheck live] folder {d.parent.name}; answers {len(t)}; reasoning chars {[len(x['reasoning']) for x in t]}; "
      f"finish {[x['finish'] for x in t]}; stages {[(x['stage'], x.get('ok'), x.get('jacc_record')) for x in a]}")
assert any(x["stage"] in ("smoke", "declined") for x in a), "no usable answer"
PY
[ $ok = 1 ] && say "ALL OK" || say "NOT OK (see above)"
