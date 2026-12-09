"""E15 arm s3: the 3 best s3 designs screened so far, as parents for the next batch (automatic part of the arm).

Usage: python3 e15_parents.py OUT.json SCREEN_DIR [SCREEN_DIR ...]
Reads SCREEN_DIR/s3/synth_nn/B*/eval_info.json (accuracy) and new_nn.py; params from the generation attempts
(smoke record) if available. Writes a JSON list of {code, acc, params, source}, best first (ties: lower B).
"""
import ast
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1]).expanduser()
cands = []
for s in sys.argv[2:]:
    for d in sorted((Path(s).expanduser() / "s3" / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
        f = d / "eval_info.json"
        if not f.is_file():
            continue
        prm = json.loads(f.read_text())["eval_args"]["prm"]
        prm = prm if isinstance(prm, dict) else ast.literal_eval(prm)
        params = None
        att = None
        for line in (d.parents[1] / "results.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["B"] == int(d.name[1:]):
                att = Path(r.get("source", "")) / "attempts.json"
        if att and att.is_file():
            ps = [a.get("params") for a in json.loads(att.read_text()) if a.get("params")]
            params = ps[-1] if ps else None
        cands.append({"code": (d / "new_nn.py").read_text(), "acc": prm["accuracy"] * 100, "params": params or 0,
                      "source": str(d)})
cands.sort(key=lambda c: -c["acc"])
OUT.write_text(json.dumps(cands[:3], indent=1))
print(f"{len(cands)} screened s3 designs; parents: " + ", ".join(f"{c['acc']:.2f}" for c in cands[:3]))
