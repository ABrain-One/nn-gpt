"""P4: build the four cells of the 2x2 (architecture x recipe), no training.
Usage: python3 p4_build.py RECORD_97.py V1.py E24_RECIPE_10EP.py OUT_DIR
  A = record architecture + record recipe       = record_97.py (37e8bbd4), unchanged
  B = record architecture + E24 recipe, 1 epoch  = the E24c file (b11b1e8c) with TOTAL_EPOCHS = 10 -> 1
  C = V1 architecture + record recipe            = P3's V1 (ae12ff99), unchanged
  D = V1 architecture + E24 recipe, 1 epoch      = V1 with train_setup/learn (the class's last two methods) replaced by
      B's, and the one adaptation V1 needs: the 5x-learning-rate group is the classifier only (V1 has no fractal
      branch, self.features); TOTAL_EPOCHS = 1 appended as in B.
Checks: B's code above train_setup equals the record's (architecture identical); D's code above train_setup equals V1's;
supported_hyperparameters identical in all four; train_setup/learn of B and D differ only in the new_params line."""
import ast
import difflib
import hashlib
import sys
from pathlib import Path

REC, V1, E24, OUT = (Path(a).expanduser() for a in sys.argv[1:5])
rec, v1, e24 = REC.read_text(), V1.read_text(), E24.read_text()
md5 = lambda s: hashlib.md5(s.encode()).hexdigest()[:8]
assert md5(rec) == "37e8bbd4" and md5(v1) == "ae12ff99" and md5(e24) == "b11b1e8c", (md5(rec), md5(v1), md5(e24))
CUT = "    def train_setup(self, prm):"
assert rec.count(CUT) == v1.count(CUT) == e24.count(CUT) == 1
assert e24.rstrip().endswith("TOTAL_EPOCHS = 10") and e24.count("TOTAL_EPOCHS = 10") == 1


def norm(s):  # blank-line-insensitive comparison
    return [l.rstrip() for l in s.splitlines() if l.strip()]


assert norm(rec.split(CUT)[0]) == norm(e24.split(CUT)[0]), "E24c architecture differs from the record"
B = e24.replace("TOTAL_EPOCHS = 10", "TOTAL_EPOCHS = 1")
OLD = "        new_params = list(self.features.parameters()) + list(self.classifier.parameters())\n"
NEW = ("        # P4 adaptation: V1 has no fractal branch (self.features); the new part is the classifier only\n"
       "        new_params = list(self.classifier.parameters())\n")
tail = B[B.index(CUT):]
assert tail.count(OLD) == 1
D = v1[:v1.index(CUT)] + tail.replace(OLD, NEW)
cells = {"A": rec, "B": B, "C": v1, "D": D}


def fn(code, name):
    for n in ast.walk(ast.parse(code)):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return ast.dump(n, include_attributes=False)


for k, c in cells.items():
    ast.parse(c)
assert len({fn(c, "supported_hyperparameters") for c in cells.values()}) == 1
assert fn(rec, "train_setup") == fn(v1, "train_setup") and fn(rec, "learn") == fn(v1, "learn")
assert fn(B, "learn") == fn(D, "learn")
d = [l for l in difflib.unified_diff(B[B.index(CUT):].splitlines(), D[D.index(CUT):].splitlines(), lineterm="", n=0)
     if l[:1] in "+-" and not l.startswith(("+++", "---"))]
print("B vs D training code diff:", d)
OUT.mkdir(parents=True, exist_ok=True)
for k, c in cells.items():
    (OUT / f"{k}.py").write_text(c)
    print(k, md5(c), len(c.splitlines()), "lines")
