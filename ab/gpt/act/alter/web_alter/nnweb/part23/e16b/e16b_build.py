"""E16b: build the four 2x2 ablation models (architecture x training), no training.

Usage: python3 e16b_build.py RECORD.py E16_1.py OUT_DIR
  A rec_arch__rec_train  = the record model as is
  B e16_arch__e16_train  = e16_1 as is
  C rec_arch__e16_train  = record code with train_setup and learn of e16_1 (word for word)
  D e16_arch__rec_train  = e16_1 code with train_setup and learn of the record (word for word); its
                           supported_hyperparameters drops 'batch' (only e16_1's train_setup read it; LEMUR rejects a
                           declared hyperparameter that the code does not use), and the record's train_setup gets
                           `self.to(self.device)` as its first line (e16_1 moves itself to the device there, the record
                           in its constructor; as in the Gate 1 transplant)
"Architecture" = everything except train_setup and learn (incl. e16_1's input re-normalisation in forward).
Writes OUT_DIR/<name>.py and prints md5s.
"""
import ast
import hashlib
import sys
from pathlib import Path

REC, E16, OUT = (Path(a).expanduser() for a in sys.argv[1:4])


def spans(src):
    t = ast.parse(src)
    net = next(n for n in t.body if isinstance(n, ast.ClassDef) and n.name == "Net")
    m = {f.name: (f.lineno, f.end_lineno) for f in net.body if isinstance(f, ast.FunctionDef)}
    shp = next(n for n in t.body if isinstance(n, ast.FunctionDef) and n.name == "supported_hyperparameters")
    return m, (shp.lineno, shp.end_lineno)


def methods_of(src):
    L, (m, _) = src.splitlines(), spans(src)
    return {k: L[m[k][0] - 1:m[k][1]] for k in ("train_setup", "learn")}


def transplant(src, donor):
    L, (m, _) = src.splitlines(), spans(src)
    for name in sorted(("train_setup", "learn"), key=lambda k: -m[k][0]):
        a, b = m[name]
        L[a - 1:b] = donor[name]
    return "\n".join(L) + "\n"


rec, e16 = REC.read_text(), E16.read_text()
C = transplant(rec, methods_of(e16))
rm = methods_of(rec)
rm["train_setup"] = rm["train_setup"][:1] + ["        self.to(self.device)"] + rm["train_setup"][1:]
D = transplant(e16, rm)
L, (_, (a, b)) = D.splitlines(), spans(D)
L[a - 1:b] = ["def supported_hyperparameters():", "    return {'lr', 'momentum', 'transform'}"]
D = "\n".join(L) + "\n"
OUT.mkdir(parents=True, exist_ok=True)
for name, code in (("rec_arch__rec_train", rec), ("e16_arch__e16_train", e16), ("rec_arch__e16_train", C),
                   ("e16_arch__rec_train", D)):
    ast.parse(code)
    (OUT / f"{name}.py").write_text(code)
    print(f"{name:22s} md5 {hashlib.md5(code.encode()).hexdigest()[:8]}  {len(code.splitlines())} lines")
