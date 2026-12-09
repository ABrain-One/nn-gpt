#!/bin/bash
# P9 pre-check for one machine (no training): files and md5, GPU, LLM, edit_fewshot version, donor pool (built into a
# temporary file and printed), self-test, ONE live proposal per arm given (thinking off). Writes dataframe_path.txt.
# Usage: bash ~/p9/p9_precheck.sh C S   (the arms that will run on this machine)
set -u
X=~/p9; ok=1; say() { echo "[precheck P9 $*]"; }
for a in "$@"; do [ -e ~/P9_combine_1epoch/$a ] && { say "~/P9_combine_1epoch/$a exists"; ok=0; }; done
say "host $(hostname); md5: $(cd $X && md5sum p9_gen.py p9_round.sh p9_machine.sh p9_pool.py p9_compare.py p7_select.py p7_decide.py p7c_setup.py p7b_arm_summary.py p7_ladder.py p5_sim.py p2_gen.py p2_prm.py p1_library.py e15_parents.py e15_screen_setup.py e15_mh.py retrain_exp_e14.py p1_waitmem.sh record_97.py | cut -c1-8 | tr '\n' ' ')"
for f in ~/e15/dataset_sigs.npz ~/nn-gpt/.venv/bin/activate ~/nn-gpt-exp5/ab/gpt/util/knowledge/exp5/edit_fewshot.py; do
  [ -e $f ] || { say "MISSING $f"; ok=0; }; done
EFM=$(md5sum ~/nn-gpt-exp5/ab/gpt/util/knowledge/exp5/edit_fewshot.py | cut -c1-8)
[ "$EFM" = "5f5bd76e" ] && say "edit_fewshot.py 5f5bd76e ok" || { say "edit_fewshot.py is $EFM, expected 5f5bd76e"; ok=0; }
DF=""; for f in ~/E14_gate1_record-vs-top5_1epoch/record/synth_nn/B0/dataframe.df ~/p4/dataframe.df ~/p3/dataframe.df ~/E17_qwen38_architecture-only_fixed-recipe_vs-C_1epoch/bar/dataframe.df; do
  [ -f $f ] && [ "$(md5sum $f | cut -c1-8)" = "b337aedc" ] && { DF=$f; break; }; done
[ -n "$DF" ] && { echo $DF > $X/dataframe_path.txt; say "dataframe $DF b337aedc"; } || { say "no dataframe.df b337aedc"; ok=0; }
say "GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader)"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | while read l; do say "  process $l $(ps -o user= -p ${l%%,*} 2>/dev/null)"; done
pgrep -af '^python .*retrain_exp_e1[4]' && { say "another retrain is running"; ok=0; }
curl -s -m 10 http://132.187.14.67:30005/v1/models | grep -q '"qwen38-27b"' && say "LLM qwen38-27b served" || { say "LLM NOT reachable"; ok=0; }
T=/tmp/p9pre_$(echo "$@" | tr ' ' '_'); rm -rf $T; mkdir -p $T
( source ~/nn-gpt/.venv/bin/activate && cd ~/nn-gpt && python $X/p9_pool.py $T/pool.json ) 2>&1 | grep -v "^LEMUR" | sed 's/^/[pool] /' || ok=0
say "pool md5 $(md5sum $T/pool.json | cut -c1-8)"
source ~/nn-gpt/.venv/bin/activate
( cd ~/nn-gpt && python $X/p1_library.py $T/lib > /dev/null ) || { say "library failed"; ok=0; }
cd ~/nn-gpt-exp5 && export PYTHONPATH=~/nn-gpt-exp5
timeout 1200 python $X/p9_gen.py --arm $1 --pool $T/pool.json --sigs ~/e15/dataset_sigs.npz --base $X/record_97.py --base_acc 0.9681 \
  --extra_info /dev/null --set $T/lib/set_p1.csv --selftest $X/record_97.py,$X/p1_selftest_design.py 2>&1 | grep '\[p9 selftest' || { say "self-test failed"; ok=0; }
for a in "$@"; do
  say "live test arm $a: one proposal (a few minutes)"
  timeout 1800 python $X/p9_gen.py --arm $a --pool $T/pool.json --sigs ~/e15/dataset_sigs.npz --base $X/record_97.py --base_acc 0.9681 \
    --refs /dev/null --set $T/lib/set_p1.csv --extra_info $T/lib/extra_library.json --target_epochs 1 --max_new_tokens 8192 \
    --workers 1 --vllm_url http://132.187.14.67:30005/v1 --vllm_model qwen38-27b --samples 1 --seed 94999 --out $T/gen_$a --name live \
    > $T/live_$a.log 2>&1; grep -E "^\[1/1\]|restored" $T/live_$a.log | sed "s/^/[live $a] /"
  python - $T/gen_$a/live $a <<'PY' || ok=0
import json, sys
from pathlib import Path
ds = [d for sub in ("synth_nn", "failed") for d in Path(sys.argv[1]).glob(f"{sub}/B0")]
a = json.loads((ds[0] / "attempts.json").read_text())
r = [json.loads(l) for l in (Path(sys.argv[1]) / "results.jsonl").read_text().splitlines()][0]
t = json.loads((ds[0] / "transcript.json").read_text())
print(f"[live {sys.argv[2]}] donors {r.get('donors')}; folder {ds[0].parent.name}; stages {[(x['stage'], x.get('ok'), x.get('jacc_record'), x.get('params'), str(x.get('error', ''))[:60]) for x in a]}")
print(f"[live {sys.argv[2]}] donors in prompt: {'DONOR A' in t[0]['user'] and 'DONOR B' in t[0]['user']}; reason: {t[-1]['answer'].split('<reason>')[-1][:300]!r}")
assert r.get("donors") and "DONOR A" in t[0]["user"], "donors missing"
assert any(x["stage"] == "smoke" for x in a), "no usable answer"
PY
done
[ $ok = 1 ] && say "ALL OK" || say "NOT OK (see above)"
