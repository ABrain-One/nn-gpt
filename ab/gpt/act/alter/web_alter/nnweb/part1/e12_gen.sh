#!/bin/bash
# E12 stage 1 on .57 (pre-registered 5 Nov): retrieval (web in 3 parallel parts, up to 4 rounds; own without pages),
# inputs, generation (Qwen3.8 on the DGX, seed 12000, 3 models per change, smoke tests on the CPU), lock, the find
# originals (3 per network) and the split of the networks between .57 and .56. No GPU. Own folder; stops at the first
# error. Find training then runs with e12_train.sh on both machines.
set -u
E=~/E12_qwen38_web-find-and-verify_changes_web-vs-own_27nets
URL=http://132.187.14.67:30038/v1; M=qwen3.8-27b
SET=~/E9_qwen36_find-and-verify_noweb_27nets/generation/set_exp7.csv
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAILED: $*"; exit 1; }
manifest() { (cd $E && find "$1" -type f | sort | xargs md5sum > $E/manifest_$1.md5) && log "manifest $1: $(wc -l < $E/manifest_$1.md5) files"; }
[ -e $E ] && fail "$E exists"
mkdir -p $E
source ~/nn-gpt/.venv/bin/activate || fail "venv"
curl -s -m 10 $URL/models | grep -q "\"$M\"" || fail "$M not served at $URL"
export CUDA_VISIBLE_DEVICES=""
log "1/6 retrieval: own (no pages) and web (3 parts, up to 4 rounds)"
cd ~/nn-gpt || fail "nn-gpt"
NETS=$(python3 -c "import pandas as pd; print(','.join(pd.read_csv('$SET')['nn']))")
PARTS=$(python3 -c "n='$NETS'.split(','); print(' '.join(','.join(n[i::3]) for i in range(3)))")
PYTHONPATH=$HOME/nn-gpt python ~/thesis_evidence/e12_reader.py --set $SET --out $E/reader/own --pages none \
  --vllm_url $URL --vllm_model $M > $E/reader_own.log 2>&1 || fail "reader own (see $E/reader_own.log)"
i=0; pids=""
for P in $PARTS; do
  i=$((i+1))
  PYTHONPATH=$HOME/nn-gpt python ~/thesis_evidence/e12_reader.py --set $SET --out $E/reader/web_$i --pages search \
    --rounds 4 --only "$P" --vllm_url $URL --vllm_model $M > $E/reader_web_$i.log 2>&1 &
  pids="$pids $!"
done
for p in $pids; do wait $p || fail "a web reader part failed (see $E/reader_web_*.log)"; done
tail -qn 1 $E/reader_own.log $E/reader_web_*.log
log "2/6 inputs"
python ~/thesis_evidence/e12_prepare.py $E/reader/web_1,$E/reader/web_2,$E/reader/web_3 $E/reader/own $SET $E/inputs \
  || fail "inputs"
log "3/6 generation (seed 12000, 3 models per change, smoke tests on the CPU)"
cd ~/nn-gpt-exp5 || fail "worktree"
for run in web1 web2 web3 own1 own2 own3; do
  ONLY=$(python3 -c "import json; print(','.join(json.load(open('$E/inputs/$run.json'))))")
  [ -z "$ONLY" ] && { log "$run: no change, skipped"; continue; }
  PYTHONPATH=$HOME/nn-gpt-exp5 python ~/thesis_evidence/e12_forced.py --set $E/inputs/set_e12.csv --seed 12000 \
    --samples 3 --vllm_url $URL --vllm_model $M --extra_info $E/inputs/$run.json --only "$ONLY" --out $E/generation \
    --name $run > $E/generation_$run.log 2>&1 || fail "generation $run (see $E/generation_$run.log)"
  grep "^\[exp5\] done" $E/generation_$run.log
done
log "4/6 lock generation"
chmod -R a-w $E/reader $E/inputs $E/generation && manifest generation
log "5/6 find originals (3 per network with any change)"
RUNS=$(for r in web1 web2 web3 own1 own2 own3; do [ -d $E/generation/$r ] && echo -n "$E/generation/$r "; done)
python ~/thesis_evidence/e12_originals.py 3 $E/originals_find $RUNS || fail "originals"
log "6/6 split of the networks (sorted, alternately .57 and .56)"
python3 - $E <<'PY'
import json, sys
from pathlib import Path
E = Path(sys.argv[1])
nets = sorted({json.loads(l)["nn"].split("-")[0] for l in (E / "originals_find" / "results.jsonl").read_text().splitlines() if l.strip()})
split = {"57": nets[0::2], "56": nets[1::2]}
(E / "inputs_split.json").write_text(json.dumps(split, indent=1))
print({k: len(v) for k, v in split.items()}, split)
PY
log "E12 GENERATION DONE; next: e12_train.sh find on .57 and on .56"
