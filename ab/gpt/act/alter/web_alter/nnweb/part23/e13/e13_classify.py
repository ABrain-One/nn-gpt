"""Structural class and size of every generated model of one or more runs (read-only).

kept = share of the original's ARCHITECTURE lines (imports and the protected functions supported_hyperparameters,
train_setup, learn removed; comments and blank lines removed) found in the new file (difflib on stripped lines):
  replacement < 0.25 <= rewrite < 0.75 <= local.
Parameters: Net((1, 3, 32, 32), (10,), prm, cpu) in a subprocess (GPU hidden, 120 s), as count_params.py.
Writes RUN/structure.csv per run and prints a summary per run.
Usage (venv active): python e13_classify.py RUN [RUN ...]"""
import ast
import difflib
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

PROT = {"supported_hyperparameters", "train_setup", "learn"}
BUILD = r"""
import importlib.util, json, sys
import pandas as pd, torch
f, df = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("m", f); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
prm = {}
try:
    prm = dict(pd.read_pickle(df).get("prm") or {})
except Exception:
    pass
prm.setdefault("lr", 0.01); prm.setdefault("momentum", 0.9); prm.setdefault("dropout", 0.0)
net = m.Net((1, 3, 32, 32), (10,), prm, torch.device("cpu"))
print("PARAMS " + json.dumps(sum(p.numel() for p in net.parameters())))
"""


def arch_lines(src):
    lines = src.splitlines()
    drop = set()
    try:
        for node in ast.walk(ast.parse(src)):
            if (isinstance(node, ast.FunctionDef) and node.name in PROT) or isinstance(node, (ast.Import, ast.ImportFrom)):
                drop.update(range(node.lineno - 1, node.end_lineno))
    except SyntaxError:
        pass
    return [l.strip() for i, l in enumerate(lines) if i not in drop and l.strip() and not l.strip().startswith("#")]


def kept_share(orig, new):
    a, b = arch_lines(orig), arch_lines(new)
    m = sum(x.size for x in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
    return m / max(1, len(a))


def params(f, df):
    try:
        r = subprocess.run([sys.executable, "-c", BUILD, str(f), str(df)], capture_output=True, text=True, timeout=120,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), cwd=f.parent)
    except subprocess.TimeoutExpired:
        return None
    line = next((l for l in r.stdout.splitlines() if l.startswith("PARAMS ")), None)
    return json.loads(line[7:]) if line else None


def klass(k):
    return "replacement" if k < 0.25 else "rewrite" if k < 0.75 else "local"


for run in map(lambda s: Path(s).expanduser(), sys.argv[1:]):
    rows = []
    for line in (run / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        d = run / "synth_nn" / f"B{r['B']}"
        rec = dict(B=r["B"], nn=r["nn"], sample=r.get("sample"), code=bool(r.get("code")), smoke=r.get("smoke_last"))
        if rec["code"] and (d / "new_nn.py").exists():
            org = next(d.glob("original_*.py"))
            o, n = org.read_text(), (d / "new_nn.py").read_text()
            k = kept_share(o, n)
            po, pn = params(org, d / "dataframe.df"), params(d / "new_nn.py", d / "dataframe.df")
            rec.update(kept=round(k, 3), cls=klass(k), params=pn, params_orig=po,
                       ratio=round(pn / po, 3) if pn and po else None)
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(run / "structure.csv", index=False)
    c = df[df.code]
    print(f"== {run.name}: {len(df)} jobs, code {len(c)}, smoke OK {int(df.smoke.fillna(False).astype(bool).sum())}")
    if len(c):
        for cl, g in c.groupby("cls"):
            print(f"   {cl:11s} {len(g):3d}  median kept {g.kept.median():.2f}  median params x{g.ratio.median():.2f}"
                  f"  <=1.5x: {int((g.ratio <= 1.5).sum())}  smaller: {int((g.ratio < 1).sum())}")
