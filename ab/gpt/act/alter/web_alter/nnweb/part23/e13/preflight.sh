#!/bin/bash
# E13 preflight on .57 (read-only, no GPU, no LLM generation): checks the services and the code E13 needs.
set -u
URL=http://132.187.14.67:30005/v1; M=qwen38-27b; SCH=http://132.187.14.67:31007
echo "== qwen ($URL)"; curl -s -m 10 $URL/models | grep -o "\"id\":\"[^\"]*\"" | head -3 || echo "NOT REACHABLE"
echo "== sch ($SCH)"; curl -s -m 60 -H "Content-Type: application/json" -d '{"q":"CIFAR-10 ResNet-9 fast training","n":2,"with_html":false,"lang":"en"}' $SCH/sch | head -c 300; echo
echo "== worktrees"; for d in ~/nn-gpt ~/nn-gpt-exp5; do [ -d $d ] && echo "$d $(git -C $d rev-parse --short HEAD 2>/dev/null)"; done
echo "== set of the 27"; ls -l ~/E9_qwen36_find-and-verify_noweb_27nets/generation/set_exp7.csv
echo "== accuracy predictor code"; ls ~/nn-gpt*/ab/gpt/act/acc_predictor/infer.py 2>/dev/null | head -3
echo "== disk"; df -h ~ | tail -1
