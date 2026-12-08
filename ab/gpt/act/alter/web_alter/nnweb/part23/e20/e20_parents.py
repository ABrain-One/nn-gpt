"""E20: the 3 best designs of ONE arm screened so far in this generation, as that arm's parents for the next round.
= e15_parents.py (7f0b8a68) with the arm folder as an argument instead of the fixed "s3"; each arm sees only its own
designs, so the arms stay separate.

Usage: python3 e20_parents.py ARM OUT.json SCREEN_DIR [SCREEN_DIR ...]   (ARM = k0 or k1)
Reads SCREEN_DIR/ARM/synth_nn/B*/eval_info.json (accuracy; only trainings that used their settings) and new_nn.py;
params from the generation attempts if available. Writes a JSON list of {code, acc, params, source}, best first
(ties: earlier round, lower B).
"""
import ast
import json
import sys
from pathlib import Path

ARM, OUT = sys.argv[1], Path(sys.argv[2]).expanduser()
if ARM not in ("k0", "k1"):
    sys.exit(f"unknown arm {ARM}")
cands = []
for ri, s in enumerate(sys.argv[3:]):
    run = Path(s).expanduser() / ARM
    for d in sorted((run / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
        f = d / "eval_info.json"
        if not f.is_file():
            continue
        prm = json.loads(f.read_text())["eval_args"]["prm"]
        prm = prm if isinstance(prm, dict) else ast.literal_eval(prm)
        over = json.loads((d / "prm_override.json").read_text())
        if any(prm.get(k) != v for k, v in over.items()):
            continue
        params, att = None, None
        for line in (run / "results.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["B"] == int(d.name[1:]):
                att = Path(r.get("source", "")) / "attempts.json"
        if att and att.is_file():
            ps = [a.get("params") for a in json.loads(att.read_text()) if a.get("params")]
            params = ps[-1] if ps else None
        cands.append({"code": (d / "new_nn.py").read_text(), "acc": prm["accuracy"] * 100, "params": params or 0,
                      "source": str(d), "_key": (-prm["accuracy"], ri, int(d.name[1:]))})
cands.sort(key=lambda c: c["_key"])
for c in cands:
    del c["_key"]
OUT.write_text(json.dumps(cands[:3], indent=1))
print(f"{ARM}: {len(cands)} screened designs; parents: " + ", ".join(f"{c['acc']:.2f}" for c in cands[:3]))
