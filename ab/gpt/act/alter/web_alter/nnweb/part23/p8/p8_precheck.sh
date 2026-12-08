#!/bin/bash
# P8 pre-check on .58 (no training): files and md5, venv, GPU, a dataframe.df with md5 b337aedc (the one P2-P7 use).
set -u
X=~/p8; ok=1; say() { echo "[precheck P8] $*"; }
[ -e ~/P8_hpo_record-vs-P5cand1_1epoch ] && { say "output exists"; ok=0; }
say "host $(hostname); md5: $(cd $X && md5sum p8_setup.py p8_select.py p8_report.py p8_all.sh retrain_exp_e14.py p1_waitmem.sh record_97.py base_p5f_cand1.py 2>&1 | cut -c1-8 | tr '\n' ' ')"
[ "$(md5sum $X/base_p5f_cand1.py 2>/dev/null | cut -c1-8)" = "79cb69be" ] || { say "base missing or wrong md5"; ok=0; }
[ -e ~/nn-gpt/.venv/bin/activate ] || { say "MISSING ~/nn-gpt/.venv"; ok=0; }
DF=$(find ~ -maxdepth 7 -name dataframe.df -size -2M 2>/dev/null | while read f; do [ "$(md5sum "$f" | cut -c1-8)" = "b337aedc" ] && { echo "$f"; break; }; done)
[ -n "$DF" ] && { echo "$DF" > $X/dataframe_path.txt; say "dataframe $DF b337aedc"; } || { say "no dataframe.df with md5 b337aedc (copy ~/p4/dataframe.df from .56)"; ok=0; }
say "GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>&1)"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | while read l; do say "  process $l $(ps -o user= -p ${l%%,*} 2>/dev/null)"; done
pgrep -af '^python .*retrain_exp_e1[4]' && { say "another retrain is running"; ok=0; }
( source ~/nn-gpt/.venv/bin/activate && cd ~/nn-gpt && python -c "import torch, ab.nn; print('[precheck P8] torch', torch.__version__, 'cuda', torch.cuda.is_available())" ) || ok=0
[ $ok = 1 ] && say "ALL OK" || say "NOT OK (see above)"
