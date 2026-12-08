#!/bin/bash
# P13 pre-check for one machine (no training): files and md5, GPU, LLM, edit_fewshot version, self-test (base rejected as
# too similar, an unrelated design accepted, a design with its backbone outside "backbone*" rejected), ONE live proposal
# per arm given (thinking off). Writes dataframe_path.txt.  Usage: bash ~/p13/p13_precheck.sh W N   (arms for this machine)
set -u
X=~/p13; ok=1; say() { echo "[precheck P13 $*]"; }
for a in "$@"; do [ -e ~/P13_weakness-prompt_1epoch/$a ] && { say "~/P13_weakness-prompt_1epoch/$a exists"; ok=0; }; done
say "host $(hostname); md5: $(cd $X && md5sum p13_gen.py p13_round.sh p13_machine.sh p13c_setup.py p13_compare.py base_p13.py p7_select.py p7_decide.py p7b_arm_summary.py p5_sim.py p2_gen.py p2_prm.py p1_library.py e15_parents.py e15_screen_setup.py e15_mh.py retrain_exp_e14.py p1_waitmem.sh | cut -c1-8 | tr '\n' ' ')"
[ "$(md5sum $X/base_p13.py | cut -c1-8)" = "a4cd92b8" ] || { say "base md5 wrong"; ok=0; }
for f in ~/e15/dataset_sigs.npz ~/nn-gpt/.venv/bin/activate ~/nn-gpt-exp5/ab/gpt/util/knowledge/exp5/edit_fewshot.py; do
  [ -e $f ] || { say "MISSING $f"; ok=0; }; done
EFM=$(md5sum ~/nn-gpt-exp5/ab/gpt/util/knowledge/exp5/edit_fewshot.py | cut -c1-8)
[ "$EFM" = "5f5bd76e" ] && say "edit_fewshot.py 5f5bd76e ok" || { say "edit_fewshot.py is $EFM, expected 5f5bd76e"; ok=0; }
DF=""; for f in $(cat ~/p12/dataframe_path.txt 2>/dev/null) $(cat ~/p11/dataframe_path.txt 2>/dev/null) ~/E14_gate1_record-vs-top5_1epoch/record/synth_nn/B0/dataframe.df ~/p4/dataframe.df ~/p3/dataframe.df; do
  [ -f $f ] && [ "$(md5sum $f | cut -c1-8)" = "b337aedc" ] && { DF=$f; break; }; done
[ -n "$DF" ] && { echo $DF > $X/dataframe_path.txt; say "dataframe $DF b337aedc"; } || { say "no dataframe.df b337aedc"; ok=0; }
say "GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader)"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | while read l; do say "  process $l $(ps -o user= -p ${l%%,*} 2>/dev/null)"; done
pgrep -u "$(whoami)" -af '^python .*retrain_exp_e1[4]' | grep -v "/P12_designer-on-V2S-recipe_1epoch/" && { say "another retrain of yours (not P12) is running"; ok=0; }
say "P12 running: $(pgrep -fc '^bash /home/shah/p12/p12_machine.sh') (P13 waits for it)"
curl -s -m 10 http://132.187.14.67:30005/v1/models | grep -q '"qwen38-27b"' && say "LLM qwen38-27b served" || { say "LLM NOT reachable"; ok=0; }
T=/tmp/p13pre_$(echo "$@" | tr ' ' '_'); rm -rf $T; mkdir -p $T
source ~/nn-gpt/.venv/bin/activate
( cd ~/nn-gpt && python $X/p1_library.py $T/lib > /dev/null ) || { say "library failed"; ok=0; }
cd ~/nn-gpt-exp5 && export PYTHONPATH=~/nn-gpt-exp5
timeout 1800 python $X/p13_gen.py --arm $1 --sigs ~/e15/dataset_sigs.npz --base $X/base_p13.py --base_acc 0.9707 \
  --extra_info /dev/null --set $T/lib/set_p1.csv --selftest $X/base_p13.py,$X/p12_selftest_design.py,$X/p13_selftest_badname.py 2>&1 \
  | grep '\[p13 selftest' > $T/selftest.txt || { say "self-test failed"; ok=0; }
cut -c1-330 $T/selftest.txt
python3 - $T/selftest.txt <<'PY' || ok=0
import json, sys
# the self-test prints json.dumps(...)[:400] (may be cut), so read the fields as text
r = {l.split("]")[1].split(":")[0].strip(): l.split(": ", 1)[1] for l in open(sys.argv[1]) if "{" in l}
assert '"ok": false' in r["base_p13.py"], "base should be rejected (too similar to the model to improve)"
assert '"ok": true' in r["p12_selftest_design.py"], "unrelated design should pass"
assert '"ok": false' in r["p13_selftest_badname.py"] and "backbone" in r["p13_selftest_badname.py"], "backbone naming not enforced"
print("[precheck P13 self-test] as expected: base rejected, unrelated design accepted, backbone outside 'backbone*' rejected")
PY
for a in "$@"; do
  say "live test arm $a: one proposal (a few minutes)"
  timeout 1800 python $X/p13_gen.py --arm $a --sigs ~/e15/dataset_sigs.npz --base $X/base_p13.py --base_acc 0.9707 \
    --refs /dev/null --set $T/lib/set_p1.csv --extra_info $T/lib/extra_library.json --target_epochs 1 --max_new_tokens 8192 \
    --workers 1 --vllm_url http://132.187.14.67:30005/v1 --vllm_model qwen38-27b --samples 1 --seed 97999 --out $T/gen_$a --name live \
    > $T/live_$a.log 2>&1; grep -E "^\[1/1\]|restored|^\[p13\] arm" $T/live_$a.log | sed "s/^/[live $a] /"
  python - $T/gen_$a/live $a <<'PY' || ok=0
import json, sys
from pathlib import Path
ds = [d for sub in ("synth_nn", "failed") for d in Path(sys.argv[1]).glob(f"{sub}/B0")]
a = json.loads((ds[0] / "attempts.json").read_text())
t = json.loads((ds[0] / "transcript.json").read_text())
print(f"[live {sys.argv[2]}] folder {ds[0].parent.name}; stages {[(x['stage'], x.get('ok'), x.get('jacc_record'), x.get('params'), str(x.get('error', ''))[:70]) for x in a]}")
print(f"[live {sys.argv[2]}] reason: {t[-1]['answer'].split('<reason>')[-1][:300]!r}")
assert any(x["stage"] == "smoke" for x in a), "no usable answer"
PY
done
[ $ok = 1 ] && say "ALL OK" || say "NOT OK (see above)"
