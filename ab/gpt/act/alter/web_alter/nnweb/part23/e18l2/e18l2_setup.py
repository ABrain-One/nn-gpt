"""E18L2 setup (no training): the ladder architectures over 50 epochs with one common recipe that keeps learning.

Usage (on .57, nn-gpt venv for the smoke test): python e18l2_setup.py OUT_DIR STEP3.py
Runs, 4 trainings each, interleaved, all with the record's settings (lr 0.002, batch 64, momentum 0.75, norm_32_flip):
  A_record  the from-scratch record as is (392818cf; AdamW constant lr, betas (momentum, 0.999), wd 1e-4, clip 3)
  e17_2_R   e17_2 (ec48a8b6) with the record's train_setup and learn
  step1_R   step1 (2d342668, E18 g4) with the record's train_setup and learn
  step3_R   step3 (2d3b5b81, E19 g3) with the record's train_setup and learn
Transplant: Net.train_setup and Net.learn are replaced by the record's source (one line self.to(self.device) added at
the start of train_setup, as in Gate 1); supported_hyperparameters must already be the record's {'lr', 'momentum'}.
Everything else (the architecture) stays character-identical; checked by AST. Each run gets a CPU smoke test
(build at (1, 3, 32, 32), train_setup, learn on 2 random batches of 8, eval forward, output (8, 10)).
dataframe.df from the Gate 1 record folder on .57 (as E18L).
"""
import ast
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

OUT, STEP3 = (Path(a).expanduser() for a in sys.argv[1:3])
if OUT.exists():
    sys.exit(f"{OUT} exists")
H = Path.home()
REC_DF = H / "E14_gate1_record-vs-top5_1epoch/record/synth_nn/B0/dataframe.df"
PRM = {"lr": 0.002, "batch": 64, "momentum": 0.75, "transform": "norm_32_flip"}
SRC = {"record": (H / "e16b/models/rec_arch__rec_train.py", "392818cf"),
       "e17_2": (H / "E17_candidates/e17_2.py", "ec48a8b6"),
       "step1": (H / "E18L_ladder_50epochs_3x/step1/synth_nn/B0/new_nn.py", "2d342668"),
       "step3": (STEP3, "2d3b5b81")}
N = 4


def md5(b):
    return hashlib.md5(b).hexdigest()[:8]


def net_methods(src):
    tree = ast.parse(src)
    net = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Net")
    return {f.name: f for f in net.body if isinstance(f, ast.FunctionDef)}


def seg(src, node):
    lines = src.splitlines(keepends=True)
    return "".join(lines[node.lineno - 1:node.end_lineno])


def shp(src):
    f = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "supported_hyperparameters")
    return ast.literal_eval(f.body[-1].value)


code = {}
for k, (f, h) in SRC.items():
    b = f.read_bytes()
    if md5(b) != h:
        sys.exit(f"{k}: md5 {md5(b)} != {h} ({f})")
    code[k] = b.decode()
rec = code["record"]
rm = net_methods(rec)
ts = seg(rec, rm["train_setup"])
first = ts.index("\n") + 1
ts = ts[:first] + "        self.to(self.device)\n" + ts[first:]
ln = seg(rec, rm["learn"])


def transplant(src):
    if shp(src) != shp(rec):
        sys.exit(f"supported_hyperparameters {shp(src)} != record {shp(rec)}")
    m = net_methods(src)
    a, b = m["train_setup"], m["learn"]
    lines = src.splitlines(keepends=True)
    parts = sorted([(a.lineno, a.end_lineno, ts), (b.lineno, b.end_lineno, ln)], reverse=True)
    for lo, hi, new in parts:
        lines[lo - 1:hi] = [new]
    out = "".join(lines)
    # architecture unchanged: every top-level node and every Net method except the two is identical (AST dump)
    t0, t1 = ast.parse(src), ast.parse(out)
    keep = lambda t: [ast.dump(n) for n in t.body if not (isinstance(n, ast.ClassDef) and n.name == "Net")]
    assert keep(t0) == keep(t1), "top level changed"
    m1 = net_methods(out)
    for k2 in m:
        if k2 not in ("train_setup", "learn"):
            assert ast.dump(m[k2]) == ast.dump(m1[k2]), k2
    assert ast.dump(m1["learn"]) == ast.dump(rm["learn"])
    return out


def smoke(path):
    import torch
    spec = importlib.util.spec_from_file_location("m", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    dev = torch.device("cpu")
    net = mod.Net((1, 3, 32, 32), (10,), PRM, dev)
    net.train_setup(PRM)
    x, y = torch.randn(8, 3, 32, 32), torch.randint(0, 10, (8,))
    net.learn([(x, y), (x, y)])
    net.eval()
    with torch.no_grad():
        o = net(x)
    assert tuple(o.shape) == (8, 10), o.shape
    return sum(p.numel() for p in net.parameters())


RUNS = [("A_record", rec), ("e17_2_R", transplant(code["e17_2"])), ("step1_R", transplant(code["step1"])),
        ("step3_R", transplant(code["step3"]))]
OUT.mkdir(parents=True)
meta = []
for name, src in RUNS:
    rows = []
    for k in range(N):
        d = OUT / name / "synth_nn" / f"B{k}"
        d.mkdir(parents=True)
        (d / "new_nn.py").write_text(src)
        shutil.copy2(REC_DF, d / "dataframe.df")
        (d / "prm_override.json").write_text(json.dumps(PRM))
        rows.append({"nn": name, "B": k, "code": True})
    (OUT / name / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    p = smoke(OUT / name / "synth_nn" / "B0" / "new_nn.py")
    h = md5(src.encode())
    (OUT / name / "run_meta.json").write_text(json.dumps({"jobs": N, "run": name, "prm_override": PRM, "md5": h,
                                                          "params": p}, indent=1))
    meta.append(f"{name} md5 {h} params {p:,} smoke ok")
(OUT / "run_order.txt").write_text("\n".join(n for n, _ in RUNS) + "\n")
print(f"{OUT}: 4 runs x {N} = {4 * N} trainings (50 epochs)\n" + "\n".join(meta))
