"""E14 Gate 1 amendment: give each candidate exactly the record model's training recipe.

Usage: python3 e14_transplant.py RECORD.py CANDIDATES_DIR OUT_DIR
Replaces the methods train_setup and learn of class Net in each candidate by those of the record model
(GenFractalNet-be935b7b: AdamW lr=prm['lr'], betas=(prm['momentum'], 0.999), weight_decay 1e-4, CrossEntropyLoss,
grad-norm clipping 3), word for word, with one addition: `self.to(self.device)` as the first line of train_setup,
because the candidates (unlike the record) move themselves to the device there. Architecture code is untouched.
Writes OUT_DIR/<net>.py and prints the md5 of input and output.
"""
import ast
import hashlib
import sys
from pathlib import Path

REC, CAND, OUT = (Path(a).expanduser() for a in sys.argv[1:4])
CANDS = {"DPN131": "DPN131/small.py", "DPN107": "DPN107/r18.py", "SwinTransformer": "SwinTransformer/own.py",
         "DPN68": "DPN68/own.py", "UNet2D": "UNet2D/force.py"}


def methods(src):
    t = ast.parse(src)
    net = next(n for n in t.body if isinstance(n, ast.ClassDef) and n.name == "Net")
    return {m.name: (m.lineno, m.end_lineno) for m in net.body if isinstance(m, ast.FunctionDef)}


rsrc = REC.read_text()
rl, rm = rsrc.splitlines(), methods(rsrc)
ts = rl[rm["train_setup"][0] - 1:rm["train_setup"][1]]
ts = ts[:1] + ["        self.to(self.device)"] + ts[1:]
ln = rl[rm["learn"][0] - 1:rm["learn"][1]]
OUT.mkdir(parents=True, exist_ok=True)
for net, rel in CANDS.items():
    src = (CAND / rel).read_text()
    L, m = src.splitlines(), methods(src)
    # replace the later method first so earlier line numbers stay valid
    for name, new in sorted((("train_setup", ts), ("learn", ln)), key=lambda kv: -m[kv[0]][0]):
        a, b = m[name]
        L[a - 1:b] = new
    out = "\n".join(L) + "\n"
    ast.parse(out)
    nm = methods(out)
    assert set(nm) == set(m), (net, set(nm) ^ set(m))
    (OUT / f"{net}.py").write_text(out)
    md5 = lambda s: hashlib.md5(s.encode()).hexdigest()[:8]  # noqa: E731
    print(f"{net:16s} {rel:24s} in {md5(src)} -> out {md5(out)}  ({len(src.splitlines())} -> {len(out.splitlines())} lines)")
