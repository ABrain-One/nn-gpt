#!/bin/bash
# P2 pre-check on .57 (no training, no generation): files, GPU, LLM endpoint, protected check, p2_gen self-test.
set -u
ok=1; say() { echo "[precheck] $*"; }
for f in ~/p0/record_97.py ~/p1/p1_library.py ~/p1/e18_select.py ~/p1/e18_decide.py ~/p1/p1_waitmem.sh \
         ~/p1/p1_selftest_design.py ~/e15/e15_parents.py ~/e15/e15_screen_setup.py ~/e15/e15_mh.py ~/e15/dataset_sigs.npz \
         ~/e13/retrain_exp_e14.py ~/E14_gate1_record-vs-top5_1epoch/record/synth_nn/B0/dataframe.df \
         ~/nn-gpt-exp5/ab/gpt/util/knowledge/exp5/edit_fewshot.py ~/nn-gpt/.venv/bin/activate; do
  [ -e $f ] || { say "MISSING $f"; ok=0; }
done
say "md5: $(md5sum ~/p0/record_97.py ~/p1/e18_select.py ~/p1/e18_decide.py ~/p1/p1_library.py ~/e13/retrain_exp_e14.py ~/e15/e15_screen_setup.py ~/e15/e15_parents.py | cut -c1-8 | tr '\n' ' ')"
say "expected: 37e8bbd4 82ad0e7b 70f6bd26 d722a588 5bf4a72d 7455acf7 7f0b8a68"
say "p2 scripts: $(cd ~/p2 && md5sum p2_gen.py p2_prm.py p2_round.sh p2_all.sh p2c_setup.py p2_report.py | cut -c1-8 | tr '\n' ' ')"
[ -e ~/P2_qwen38_pretrained-architecture_training-fixed_1epoch ] && { say "P2 folder exists already"; ok=0; }
say "GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader)"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | while read l; do say "  process $l $(ps -o user= -p ${l%%,*} 2>/dev/null)"; done
curl -s -m 10 http://132.187.14.67:30005/v1/models | grep -q '"qwen38-27b"' && say "LLM endpoint: qwen38-27b served" || { say "LLM endpoint NOT reachable"; ok=0; }
pgrep -af '^python .*retrain_exp_e1[4]' && { say "another retrain is running"; ok=0; }
source ~/nn-gpt/.venv/bin/activate
cd ~/nn-gpt-exp5 && PYTHONPATH=~/nn-gpt-exp5 python - <<'PY' || ok=0
from pathlib import Path
from ab.gpt.util.knowledge.exp5 import edit_fewshot as ef
rec = (Path.home() / "p0/record_97.py").read_text()
arch = rec.replace('TorchVision("efficientnet_b1", in_channels=3)', 'TorchVision("efficientnet_b0", in_channels=3)')
train = rec.replace("momentum=prm['momentum']", "momentum=prm['momentum'], weight_decay=1e-4")
res = {}
for name, c in (("architecture change", arch), ("training change", train)):
    new, err = ef.apply_answer(rec, "<nn>\n" + c + "\n</nn>")
    res[name] = bool(new)
    print(f"[precheck] protected check, {name}: {'accepted' if new else 'rejected: ' + str(err)}")
assert res["architecture change"] and not res["training change"], "protected check does not behave as required"
PY
cd ~/nn-gpt-exp5 && PYTHONPATH=~/nn-gpt-exp5 timeout 1200 python ~/p2/p2_gen.py --sigs ~/e15/dataset_sigs.npz --base ~/p0/record_97.py \
  --base_acc 0.9681 --extra_info /dev/null --set ~/P1_qwen38_pretrained-designer-ladder_1epoch/lib/set_p1.csv \
  --selftest ~/p1/p1_selftest_design.py 2>&1 | grep '\[p2 selftest\]' || { say "self-test failed"; ok=0; }
[ $ok = 1 ] && say "ALL OK" || say "NOT OK (see above)"
