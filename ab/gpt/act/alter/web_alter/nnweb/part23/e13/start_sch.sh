#!/bin/bash
# Start sch in API-only mode on .57 (sch_api_server.py: no browser, no Xvfb, no token), port 8007 on localhost, and
# wait until a search answers. Log: ~/sch_local.log. Stop with: pkill -u $USER -f "sch_api_server[.]py"
cd ~/sch || { echo "no ~/sch"; exit 1; }
if pgrep -u "$USER" -f "sch_api_server[.]py" > /dev/null; then echo "sch already running"; else
  source .venv/bin/activate
  PYTHONPATH=$HOME/sch nohup python ~/e13/sch_api_server.py 8007 > ~/sch_local.log 2>&1 &
  echo "started sch API-only (pid $!)"
fi
for i in $(seq 1 30); do
  r=$(curl -s -m 120 -H "Content-Type: application/json" -d '{"q":"CIFAR-10 ResNet-9 fast training","n":3,"with_html":false,"lang":"en"}' http://localhost:8007/sch)
  if echo "$r" | grep -q '"items"'; then
    echo "sch answers:"
    echo "$r" | python3 -c "import json,sys; d=json.load(sys.stdin); [print(' ', it.get('url'), len(it.get('text') or ''), 'chars') for it in d.get('items', [])] or print('  (0 items)')"
    exit 0
  fi
  sleep 10
done
echo "sch does not answer; last lines of ~/sch_local.log:"; tail -20 ~/sch_local.log; exit 1
