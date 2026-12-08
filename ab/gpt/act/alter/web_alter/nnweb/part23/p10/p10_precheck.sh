#!/bin/bash
# P10 pre-check on the machine (no training): md5, dataframe, GPU, real ImageNet weights download and build of R/A/S with
# parameter counts, and one GPU forward/backward of the largest cell (A) at batch 32, 256x256, with peak memory.
set -u
X=~/p10; ok=1; say() { echo "[precheck P10] $*"; }
[ -e ~/P10_backbone-upgrade_V2S_1epoch ] && { say "output exists"; ok=0; }
say "host $(hostname); md5: $(cd $X && md5sum p10_build.py p10_setup.py p10_report.py p10_all.sh p10_cputest.py retrain_exp_e14.py p1_waitmem.sh record_97.py | cut -c1-8 | tr '\n' ' ')"
DF=""; for f in ~/E14_gate1_record-vs-top5_1epoch/record/synth_nn/B0/dataframe.df ~/p4/dataframe.df ~/p3/dataframe.df ~/p9/../E17_qwen38_architecture-only_fixed-recipe_vs-C_1epoch/bar/dataframe.df; do
  [ -f $f ] && [ "$(md5sum $f | cut -c1-8)" = "b337aedc" ] && { DF=$f; break; }; done
[ -n "$DF" ] && { echo $DF > $X/dataframe_path.txt; say "dataframe $DF b337aedc"; } || { say "no dataframe b337aedc"; ok=0; }
say "GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader)"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | while read l; do say "  process $l $(ps -o user= -p ${l%%,*} 2>/dev/null)"; done
pgrep -af '^python .*retrain_exp_e1[4]' && { say "another retrain is running"; ok=0; }
T=/tmp/p10pre; rm -rf $T; python3 $X/p10_build.py $T/cells | sed 's/^/[precheck P10] cell /'
source ~/nn-gpt/.venv/bin/activate
python $X/p10_cputest.py $T/cells --real 2>&1 | grep -E "params|Error" | sed 's/^/[precheck P10] /' || ok=0
python - $T/cells <<'PY' || ok=0
import importlib.util, sys, torch
spec = importlib.util.spec_from_file_location("A", f"{sys.argv[1]}/A.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
dev = torch.device("cuda"); torch.cuda.reset_peak_memory_stats()
net = m.Net((1, 3, 256, 256), (10,), {"lr": 0.01, "momentum": 0.9, "dropout": 0.2}, dev); net.train_setup({"lr": 0.01, "momentum": 0.9})
class L:
    def __iter__(self):
        for _ in range(2): yield torch.randn(32, 3, 256, 256), torch.randint(0, 10, (32,))
net.learn(L())
print(f"[precheck P10] GPU learn() of A at batch 32, 256x256: peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
PY
[ $ok = 1 ] && say "ALL OK" || say "NOT OK (see above)"
