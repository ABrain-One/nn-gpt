"""E13 web notes: per network and web run r (1..R), three pool entries, rotated deterministically so that each run of
a network sees a different triple and every entry is used about equally. Writes OUT/w<r>.json ({nn: note}).
Usage: python e13_notes.py POOL_JSON SET_CSV OUT [R]"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

pool = json.load(open(Path(sys.argv[1]).expanduser()))
nets = pd.read_csv(Path(sys.argv[2]).expanduser())["nn"].tolist()
out = Path(sys.argv[3]).expanduser()
R = int(sys.argv[4]) if len(sys.argv) > 4 else 5
if len(pool) < 3:
    raise SystemExit(f"pool has only {len(pool)} entries")
out.mkdir(parents=True, exist_ok=True)


def entry(e):
    s = f"[{e['id']}] {e['name']} (source: {e['url']})\n  Layout: {e['layout']}\n  Quote: \"{e['quote']}\""
    if e.get("result"):
        s += f"\n  Reported result: {e['result']}"
    if e.get("tricks"):
        s += f"\n  Training tricks credited by the source (cannot be used here, training is fixed): {e['tricks']}"
    return s


for r in range(1, R + 1):
    notes = {}
    for nn in nets:
        off = int(hashlib.md5(nn.encode()).hexdigest(), 16) % len(pool)
        idx = [(off + 3 * (r - 1) + j) % len(pool) for j in range(3)]
        notes[nn] = "\n\n".join(entry(pool[i]) for i in idx)
    (out / f"w{r}.json").write_text(json.dumps(notes, indent=1))
print(f"{R} web runs x {len(nets)} networks, pool {len(pool)} -> {out}")
