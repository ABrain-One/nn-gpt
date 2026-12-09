#!/bin/bash
# P4 pre-check on .56 (no training): files, md5, GPU, the four cells built on the CPU with the real ImageNet weights.
set -u
ok=1; say() { echo "[precheck] $*"; }
X=~/p4
for f in $X/variants/A.py $X/variants/D.py $X/dataframe.df ~/e13/retrain_exp_e14.py ~/P3_record-backbones_readout-ablation_1epoch/session/run_order.txt; do
  [ -e $f ] || { say "MISSING $f"; ok=0; }
done
say "md5: $(md5sum $X/variants/[ABCD].py ~/e13/retrain_exp_e14.py $X/dataframe.df | cut -c1-8 | tr '\n' ' ')"
say "expected: 37e8bbd4 0f9a1f4b ae12ff99 af697a23 5bf4a72d b337aedc"
[ -e ~/P4_record-vs-V1_x_recipe_1epoch/session ] && { say "P4 session exists already"; ok=0; }
say "GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader)"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | while read l; do say "  process $l $(ps -o user= -p ${l%%,*} 2>/dev/null)"; done
pgrep -af '^python .*retrain_exp_e1[4]' && { say "another retrain is running"; ok=0; }
source ~/nn-gpt/.venv/bin/activate
cd $X && CUDA_VISIBLE_DEVICES="" timeout 1500 python p4_cputest.py variants --real 2>&1 | grep -v -i warn || ok=0
[ $ok = 1 ] && say "ALL OK (compare with P4_protocol.md)" || say "NOT OK (see above)"
