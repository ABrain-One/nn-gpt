"""E12 inputs (pre-registered 5 Nov): from the reader outputs (web: search rounds, own: no pages), per arm and per
rank k = 1..3 a note file {nn: note of the k-th kept change} for e12_forced.py, the set of the 27 networks, and
candidates.csv (every change with arm, rank, kind, class, round, source). Reads only.
The web reader runs in parts (one folder per part, disjoint networks); their changes.json are merged.
Usage: python e12_prepare.py WEB_DIR[,WEB_DIR...] OWN_DIR SET_CSV OUT_DIR"""
import json
import sys
from pathlib import Path

import pandas as pd

web_ds = [Path(x).expanduser() for x in sys.argv[1].split(",")]
own_d, set_csv, out = (Path(x).expanduser() for x in sys.argv[2:5])
if out.exists():
    sys.exit(f"[e12] {out} exists")
out.mkdir(parents=True)
rows = []
for arm, ds in (("web", web_ds), ("own", [own_d])):
    ch = {}
    for d in ds:
        part = json.loads((d / "changes.json").read_text()) if (d / "changes.json").exists() else {}
        if set(part) & set(ch):
            sys.exit(f"[e12] {d}: networks in two parts: {sorted(set(part) & set(ch))}")
        ch.update(part)
    for k in (1, 2, 3):
        notes = {nn: c[k - 1]["note"] for nn, c in ch.items() if len(c) >= k}
        (out / f"{arm}{k}.json").write_text(json.dumps(notes, indent=1, ensure_ascii=False))
        for nn, c in ch.items():
            if len(c) >= k:
                rows.append(dict(arm=arm, rank=k, run=f"{arm}{k}", nn=nn, kind=c[k - 1]["kind"], cls=c[k - 1]["cls"],
                                 round=c[k - 1]["round"], url=c[k - 1]["url"], change=c[k - 1]["change"]))
s = pd.read_csv(set_csv)
s.to_csv(out / "set_e12.csv", index=False)
t = pd.DataFrame(rows)
t.to_csv(out / "candidates.csv", index=False)
print(t.groupby("arm").agg(networks=("nn", "nunique"), changes=("nn", "size")).to_string())
print(f"[e12] {len(s)} networks in the set -> {out}")
