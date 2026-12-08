"""Novelty of the E13 candidates against the NN Dataset and the web sources (read-only).

Usage (venv active, from ~/nn-gpt): python ~/e13/e13_novelty.py ~/E13_export
For every verified candidate (E13_export/candidates/<network>/<arm>.py, arms force/own/small/r18):
  architecture lines = code lines outside imports and the protected functions (supported_hyperparameters,
  train_setup, learn), comments and blank lines removed, whitespace collapsed; lines shorter than 12 characters
  are ignored (e.g. "return x").
  new lines = architecture lines of the candidate that are not in its original.
  Each new line is labelled:
    DB   the identical line occurs in the code of at least one NN Dataset network (any task, any dataset);
    WEB  not DB, but the line occurs in the web source text the force arm was given (inputs/rank/f1-f3.json);
    NEW  neither: not found anywhere in the NN Dataset.
  nearest = the NN Dataset network with the highest Jaccard similarity of architecture-line sets (and its value).
Writes E13_export/novelty/summary.csv and novelty/<network>_<arm>.txt (every new line with its label and, for DB,
one network that contains it). Line identity is a conservative test: a renamed variable makes a line "new".
"""
import ast
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import ab.nn.api as api

X = Path(sys.argv[1]).expanduser()
PROT = {"supported_hyperparameters", "train_setup", "learn"}
MINLEN = 12


def arch_lines(src):
    try:
        tree = ast.parse(src)
        skip = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in PROT:
                skip.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    except SyntaxError:
        skip = set()
    out = []
    for i, line in enumerate(src.splitlines(), 1):
        if i in skip:
            continue
        s = re.sub(r"#.*$", "", line).strip()
        s = re.sub(r"\s+", " ", s)
        if len(s) < MINLEN or s.startswith(("import ", "from ")):
            continue
        out.append(s)
    return out


# NN Dataset code: one entry per network name
try:
    df = api.data(unique_nn=True)
except Exception:
    df = api.data(only_best_accuracy=True)
df = df.dropna(subset=["nn_code"]).drop_duplicates("nn")
print(f"NN Dataset: {len(df)} networks with code")
index = defaultdict(set)          # line -> set of network names
sizes = {}
for nn, code in zip(df["nn"], df["nn_code"]):
    ls = set(arch_lines(str(code)))
    sizes[nn] = len(ls)
    for l in ls:
        index[l].add(nn)

web = ""
for k in ("f1", "f2", "f3"):
    f = X / "inputs" / "rank" / f"{k}.json"
    if f.is_file():
        web += "\n" + json.dumps(json.loads(f.read_text()), ensure_ascii=False)
web_norm = re.sub(r"\s+", " ", web.replace("\\n", "\n").replace('\\"', '"'))

out = X / "novelty"
out.mkdir(exist_ok=True)
rows = []
for d in sorted((X / "candidates").iterdir()):
    orig_f = d / "original.py"
    if not orig_f.is_file():
        continue
    orig = set(arch_lines(orig_f.read_text(errors="replace")))
    for arm in ("force", "own", "small", "r18"):
        f = d / f"{arm}.py"
        if not f.is_file():
            continue
        cand = arch_lines(f.read_text(errors="replace"))
        new = [l for l in dict.fromkeys(cand) if l not in orig]
        lab, lines_out = defaultdict(int), []
        for l in new:
            if l in index:
                lab["DB"] += 1
                lines_out.append(f"DB   {l}    [e.g. {sorted(index[l])[0]}]")
            elif l in web_norm:
                lab["WEB"] += 1
                lines_out.append(f"WEB  {l}")
            else:
                lab["NEW"] += 1
                lines_out.append(f"NEW  {l}")
        shared = defaultdict(int)
        cset = set(cand)
        for l in cset:
            for nn in index.get(l, ()):
                shared[nn] += 1
        best_nn, best_j = None, 0.0
        for nn, s in shared.items():
            j = s / (len(cset) + sizes[nn] - s)
            if j > best_j:
                best_nn, best_j = nn, j
        (out / f"{d.name}_{arm}.txt").write_text(
            f"{d.name} {arm}: {len(cset)} architecture lines, {len(new)} not in the original "
            f"(DB {lab['DB']}, WEB {lab['WEB']}, NEW {lab['NEW']}); nearest NN Dataset network {best_nn} "
            f"(Jaccard {best_j:.2f})\n\n" + "\n".join(lines_out) + "\n")
        rows.append({"network": d.name, "arm": arm, "arch_lines": len(cset), "new_lines": len(new),
                     "in_dataset": lab["DB"], "from_web_only": lab["WEB"], "not_in_dataset": lab["NEW"],
                     "share_not_in_dataset": round(lab["NEW"] / len(new), 2) if new else 0.0,
                     "nearest_dataset_network": best_nn, "nearest_jaccard": round(best_j, 3)})
with open(out / "summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{'network':17s} {'arm':6s} {'lines':>5s} {'new':>4s} {'DB':>4s} {'WEB':>4s} {'NEW':>4s}  nearest (Jaccard)")
for r in rows:
    print(f"{r['network']:17s} {r['arm']:6s} {r['arch_lines']:5d} {r['new_lines']:4d} {r['in_dataset']:4d} "
          f"{r['from_web_only']:4d} {r['not_in_dataset']:4d}  {r['nearest_dataset_network']} ({r['nearest_jaccard']:.2f})")
