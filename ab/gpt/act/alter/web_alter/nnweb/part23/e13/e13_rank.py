"""E13 pool ranking and forced web notes.

Ranks the pool by the CIFAR-10 result its source reports (largest percentage in "result"; "x% error" counts as
100 - x; entries without a number are not ranked), keeps the K best with distinct names (normalized), and writes
one note file per ranked architecture: OUT/f<k>.json = {nn: note} with the same architecture for every network.
Writes OUT/ranked.json (the K entries with their parsed result).
Usage: python e13_rank.py POOL_JSON SET_CSV OUT [K]"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

pool = json.load(open(Path(sys.argv[1]).expanduser()))
nets = pd.read_csv(Path(sys.argv[2]).expanduser())["nn"].tolist()
out = Path(sys.argv[3]).expanduser()
K = int(sys.argv[4]) if len(sys.argv) > 4 else 4
out.mkdir(parents=True, exist_ok=True)


def score(res):
    s = str(res or "").lower()
    vals = []
    for m in re.finditer(r"(\d{1,3}(?:\.\d+)?)\s*%(\s*(?:top-1\s*)?error)?", s):
        v = float(m.group(1))
        if v <= 100:
            vals.append(100 - v if m.group(2) else v)
    return max(vals) if vals else None


def key(name):
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


ranked, seen = [], set()
for e in sorted(pool, key=lambda e: (-(score(e.get("result")) or -1), e["id"])):
    sc = score(e.get("result"))
    if sc is None or key(e["name"]) in seen:
        continue
    seen.add(key(e["name"]))
    ranked.append(dict(e, reported=sc))
    if len(ranked) == K:
        break
(out / "ranked.json").write_text(json.dumps(ranked, indent=1))
for k, e in enumerate(ranked, 1):
    note = (f"[{e['id']}] {e['name']} (source: {e['url']}; reported on CIFAR-10: {e['result']})\n"
            f"  Layout: {e['layout']}\n  Quote: \"{e['quote']}\"")
    (out / f"f{k}.json").write_text(json.dumps({nn: note for nn in nets}, indent=1))
    print(f"f{k}: {e['id']} {e['name']} ({e['reported']:.2f}) {e['url']}")
