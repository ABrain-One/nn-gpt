#!/bin/bash
# P3 pre-check on .56 (no training): files, md5, GPU, variants built on the CPU with the real ImageNet weights.
set -u
ok=1; say() { echo "[precheck] $*"; }
X=~/p3
for f in $X/record_97.py $X/dataframe.df $X/variants/V1.py $X/variants/V5.py ~/e13/retrain_exp_e14.py ~/nn-gpt/.venv/bin/activate; do
  [ -e $f ] || { say "MISSING $f"; ok=0; }
done
say "md5: $(md5sum $X/record_97.py $X/variants/V[1-5].py ~/e13/retrain_exp_e14.py | cut -c1-8 | tr '\n' ' ')"
say "expected: 37e8bbd4 ae12ff99 ed8f3e8e 7fe0e933 fa33cb1d 842202cd 5bf4a72d"
say "dataframe.df md5 $(md5sum $X/dataframe.df | cut -c1-8) (copied from .57 E14_gate1 record folder)"
[ -e ~/P3_record-backbones_readout-ablation_1epoch/session ] && { say "P3 session exists already"; ok=0; }
say "GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader)"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | while read l; do say "  process $l $(ps -o user= -p ${l%%,*} 2>/dev/null)"; done
pgrep -af '^python .*retrain_exp_e1[4]' && { say "another retrain is running"; ok=0; }
source ~/nn-gpt/.venv/bin/activate
cd $X && CUDA_VISIBLE_DEVICES="" timeout 1500 python p3_cputest.py record_97.py variants --real 2>&1 | grep -v -i warn || ok=0
[ $ok = 1 ] && say "ALL OK (compare the lines above with the expected values in P3_protocol.md)" || say "NOT OK (see above)"
