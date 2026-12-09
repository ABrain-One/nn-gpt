"""E11 inputs (4 Nov, before any E11 generation). For every network with a kept web block in the web coverage test
(rounds 1-5): the first kept web block of the earliest round, and the first kept block of the no-web control (the
LLM's own knowledge) for the same network. Writes set_e11.csv (rows of set_exp7.csv), web_blocks.json and
own_blocks.json ({nn: block text in the builder's stage-1 format}) and blocks.csv. Reads only.
Usage (from ~/nn-gpt, venv active): python e11_prepare.py OUT_DIR"""
import json
import sys
from pathlib import Path

import pandas as pd

from ab.gpt.util.knowledge.webv2 import build as b

H = Path.home()
D = H / "web-coverage_iterative-search_qwen38-reader_27nets"
SET = H / "E9_qwen36_find-and-verify_noweb_27nets" / "generation" / "set_exp7.csv"
out = Path(sys.argv[1]).expanduser()
if out.exists():
    sys.exit(f"[e11] {out} exists")


def first_kept(path):
    res = {}
    for line in open(path):
        r = json.loads(line)
        k = [it for it in r.get("items", []) if it.get("decision") == "kept"]
        if k:
            res[r["nn"]] = k[0]
    return res


web = {}
for rnd in range(1, 6):
    for nn, it in first_kept(D / f"round{rnd}" / "details.jsonl").items():
        web.setdefault(nn, (rnd, it))
own = first_kept(D / "noweb_control" / "details.jsonl")
nets = sorted(web)
out.mkdir(parents=True)
s = pd.read_csv(SET)
s[s.nn.isin(nets)].to_csv(out / "set_e11.csv", index=False)
(out / "web_blocks.json").write_text(json.dumps({n: b.stage1_text([web[n][1]], 90) for n in nets}, indent=1))
(out / "own_blocks.json").write_text(json.dumps({n: b.stage1_text([own[n]], 90) for n in nets if n in own}, indent=1))
rows = [dict(nn=n, web_round=web[n][0], web_block=web[n][1]["cls"], own_block=own[n]["cls"] if n in own else "-",
             same=n in own and own[n]["cls"] == web[n][1]["cls"]) for n in nets]
pd.DataFrame(rows).to_csv(out / "blocks.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
print(f"[e11] {len(nets)} networks with a web block, {sum(n in own for n in nets)} with an own block -> {out}")
