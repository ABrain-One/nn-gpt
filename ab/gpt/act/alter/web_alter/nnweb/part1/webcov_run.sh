#!/bin/bash
# Web coverage test (3 Nov): rounds 2-5 of the bounded iterative search, each only for the networks without a kept
# block so far, then the no-web control. Own folder; CPU only (GPU hidden), so E10 keeps the GPU; touches nothing else.
set -u
D=~/web-coverage_iterative-search_qwen38-reader_27nets
URL=http://132.187.14.67:30038/v1; M=qwen3.8-27b
SET=~/E9_qwen36_find-and-verify_noweb_27nets/generation/set_exp7.csv
log() { echo "[$(date '+%F %T')] $*"; }
cd ~/nn-gpt || exit 1
source .venv/bin/activate || exit 1
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=$HOME/nn-gpt
[ -d $D/round1 ] || { log "FAILED: $D/round1 missing"; exit 1; }
curl -s -m 10 $URL/models | grep -q "\"$M\"" || { log "FAILED: $M not served at $URL"; exit 1; }
left() { python3 - "$SET" "$D" <<'PY'
import glob, json, sys
import pandas as pd
names = pd.read_csv(sys.argv[1])["nn"].tolist()
done = set()
for f in glob.glob(sys.argv[2] + "/round*/extra_info_v2.json"):
    done |= set(json.load(open(f)))
print(",".join(n for n in names if n not in done))
PY
}
for r in 2 3 4 5; do
  L=$(left)
  [ -z "$L" ] && { log "every network has a block"; break; }
  log "round $r: $(echo "$L" | tr ',' '\n' | wc -l) networks without a block"
  python ~/thesis_evidence/webcov.py --round $r --set $SET --out $D/round$r --pages search --vllm_url $URL \
    --vllm_model $M --only "$L" > $D/round$r.log 2>&1 || { log "FAILED round $r (see $D/round$r.log)"; exit 1; }
  grep -E "^networks|^decisions" $D/round$r.log
done
log "after round 5: $(echo "$(left)" | tr ',' '\n' | grep -c .) networks still without a block"
log "no-web control (the LLM's own knowledge, same filters except the quote check)"
python ~/thesis_evidence/webcov.py --round 0 --set $SET --out $D/noweb_control --pages none --vllm_url $URL \
  --vllm_model $M > $D/noweb_control.log 2>&1 || { log "FAILED control (see $D/noweb_control.log)"; exit 1; }
grep -E "^networks|^decisions" $D/noweb_control.log
log "WEB COVERAGE DONE"
