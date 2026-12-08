"""E17 post-run checks of the verified candidates (no training).

Usage (on .56, venv with numpy): python e17_check.py E17_DIR OUT_DIR
For e17_1 and e17_2 (verify/<run>/synth_nn/B0/new_nn.py) against the bar C (E17_DIR/bar/new_nn.py):
  1. are supported_hyperparameters, Net.train_setup and Net.learn identical to C (ast dump)?
  2. code md5, parameters (from the generation smoke record), round and B;
  3. MinHash similarity to each other, to C and to every parent file E17_DIR/parents_r*.json;
  4. the LLM's last <reason>. Copies the code to OUT_DIR/<run>.py and C to OUT_DIR/bar_C.py.
"""
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "e15"))
import e15_mh as mh  # noqa: E402

E, OUT = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
OUT.mkdir(parents=True, exist_ok=True)


def protected(code):
    t = ast.parse(code)
    out = {}
    for n in t.body:
        if isinstance(n, ast.FunctionDef) and n.name == "supported_hyperparameters":
            out["supported_hyperparameters"] = ast.dump(n)
        if isinstance(n, ast.ClassDef) and n.name == "Net":
            for m in n.body:
                if isinstance(m, ast.FunctionDef) and m.name in ("train_setup", "learn"):
                    out[m.name] = ast.dump(m)
    return out


C = (E / "bar" / "new_nn.py").read_text()
(OUT / "bar_C.py").write_text(C)
pc = protected(C)
sel = json.loads((E / "selection.json").read_text())["selected"]
codes = {}
parents = []
for f in sorted(E.glob("parents_r*.json")):
    for i, p in enumerate(json.load(open(f))):
        parents.append((f"{f.stem}#{i + 1}", p["code"]))
for name, s in sel.items():
    scr = Path(s["folder"])
    code = (scr / "new_nn.py").read_text()
    codes[name] = code
    (OUT / f"{name}.py").write_text(code)
    pp = protected(code)
    same = {k: pp.get(k) == pc.get(k) for k in ("supported_hyperparameters", "train_setup", "learn")}
    src = None
    for line in (scr.parents[1] / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["B"] == int(scr.name[1:]) and r.get("source"):
            src = Path(r["source"])
    sm = [a for a in json.loads((src / "attempts.json").read_text()) if a.get("stage") == "smoke"]
    out = (src / "full_output.txt").read_text(errors="replace")
    rs = re.findall(r"<reason>(.*?)</reason>", out, re.S | re.I)
    sig = mh.signature(code)
    simC = float(mh.similarity(sig, mh.signature(C)[None, :])[0])
    simP = max(((float(mh.similarity(sig, mh.signature(c)[None, :])[0]), n) for n, c in parents), default=(0.0, "-"))
    print(f"== {name}: round {s['round']} B{s['B']}, screen {s['screen_acc']:.2f}, md5 "
          f"{hashlib.md5(code.encode()).hexdigest()[:8]}, params {sm[-1].get('params')}, {len(code.splitlines())} lines")
    print(f"   protected functions identical to C: {same}")
    print(f"   similarity to C {simC:.2f}; max to a parent {simP[0]:.2f} ({simP[1]})")
    print("   reason: " + " ".join((rs[-1] if rs else "").split())[:800])
if len(codes) == 2:
    a, b = list(codes.values())
    print(f"\ne17_1 vs e17_2: identical={a == b}, similarity "
          f"{float(mh.similarity(mh.signature(a), mh.signature(b)[None, :])[0]):.2f}")
print(f"code -> {OUT}")
