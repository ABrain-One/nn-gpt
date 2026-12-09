"""Parameter count of every generated model and of its original (read-only on the sources).

Reads PACKAGE/data/models.csv (collect_evidence.py). For every distinct file (by md5) among new_nn.py and
original_*.py of the rows with code, it builds Net((1, 3, 32, 32), (10,), prm, cpu) in a separate process (GPU
hidden, 120 s timeout; prm from the model folder's dataframe.df, as in exp7_report.py) and counts the parameters and
the trainable parameters. Writes PACKAGE/data/params.csv (md5, file, params, trainable, error); rows of models.csv
join on new_nn_md5 or original_md5. Resumable: files already in params.csv are skipped.
Usage (venv active): python count_params.py PACKAGE [workers]"""
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

H = Path.home()
FOLDER = {"E10_generation": "exp8_runs", "E10_phase1_training": "exp8_d", "E10_phase2_training": "exp8_v"}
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
print("PARAMS " + json.dumps([sum(p.numel() for p in net.parameters()),
                              sum(p.numel() for p in net.parameters() if p.requires_grad)]))
"""


def build(f, df):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    try:
        r = subprocess.run([sys.executable, "-c", BUILD, str(f), str(df)], capture_output=True, text=True,
                           timeout=120, env=env, cwd=f.parent)
    except subprocess.TimeoutExpired:
        return None, None, "timeout"
    line = next((l for l in r.stdout.splitlines() if l.startswith("PARAMS ")), None)
    if line:
        p, t = json.loads(line[7:])
        return p, t, ""
    return None, None, (r.stderr.strip().splitlines() or ["no output"])[-1][:200]


def main(pkg, workers=4):
    pkg = Path(pkg).expanduser()
    out = pkg / "data" / "params.csv"
    done = {r["md5"] for r in csv.DictReader(open(out))} if out.exists() else set()
    todo = {}
    for r in csv.DictReader(open(pkg / "data" / "models.csv")):
        if r["has_code"] != "True" or not r["model_dir"]:
            continue
        d = H / FOLDER.get(r["experiment"], r["experiment"]) / r["model_dir"]
        for key, name in ((r["new_nn_md5"], "new_nn.py"), (r["original_md5"], r["original"])):
            if key and name and key not in done and key not in todo and (d / name).exists():
                todo[key] = (d / name, d / "dataframe.df")
    print(f"{len(done)} files done, {len(todo)} to build with {workers} workers", flush=True)
    new = not out.exists()
    with open(out, "a", newline="") as fh, ThreadPoolExecutor(workers) as ex:
        w = csv.writer(fh)
        if new:
            w.writerow(["md5", "file", "params", "trainable", "error"])
        futs = {ex.submit(build, f, df): (k, f) for k, (f, df) in todo.items()}
        for i, fu in enumerate(as_completed(futs), 1):
            k, f = futs[fu]
            p, t, e = fu.result()
            w.writerow([k, str(f.relative_to(H)), p, t, e])
            fh.flush()
            if i % 200 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    rows = list(csv.DictReader(open(out)))
    print(f"params.csv: {len(rows)} files, {sum(bool(r['params']) for r in rows)} built, "
          f"{sum(not r['params'] for r in rows)} not buildable")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
