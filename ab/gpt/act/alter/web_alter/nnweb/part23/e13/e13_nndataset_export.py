"""Export the E13 generated models with their training records in NN Dataset (LEMUR) layout (read-only on E13).

Usage (venv active, from ~/nn-gpt): python e13_nndataset_export.py E13_DIR OUT_DIR PREFIX
For every generated model folder of E13 with a result (screen57: force1-3, own, small, r18; verify57: verify_*),
the trained code new_nn.py is named PREFIX-<uuid4(code)> with LEMUR's own ab.nn.util.Util.uuid4, as Train.py names
generated models. Identical code (a candidate and its verification copies) gets one name. Written:
  OUT/ab/nn/nn/<name>.py                                                  the code as trained
  OUT/ab/nn/stat/train/img-classification_cifar-10_acc_<name>/1.json     every training of that code, appended with
                                                                          LEMUR's ab.nn.util.db.Calc.save_results,
                                                                          record = eval_args.prm of eval_info.json
  OUT/e13_name_map.csv     name, arm, network, run, B, accuracy, source (screen or verify)
The originals are not exported (they are in the dataset already). The model descriptions (ab/nn/stat/nn/<name>.json)
are made afterwards inside a clone of the dataset with LEMUR's NNAnalysis.log_nn_stat, which reads from the database.
"""
import ast
import csv
import json
import sys
from pathlib import Path

from ab.nn.util.Util import uuid4
from ab.nn.util.db.Calc import save_results

E, OUT, PREFIX = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser(), sys.argv[3]
RUNS = [("screen57", r, r) for r in ("force1", "force2", "force3", "own", "small", "r18")] + \
       [("verify57", f"verify_{a}", a) for a in ("force", "own", "small", "r18")]
short = lambda n: n.split("-")[0] if n.count("-") >= 4 else n  # noqa: E731
names, rows, n_rec = {}, [], 0
for phase, run, arm in RUNS:
    base = E / phase / run
    for line in (base / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        d = base / "synth_nn" / f"B{r['B']}"
        info, code_f = d / "eval_info.json", d / "new_nn.py"
        if not (info.is_file() and code_f.is_file()):
            continue
        code = code_f.read_text()
        name = f"{PREFIX}-{uuid4(code)}"
        if name not in names:
            names[name] = code
            (OUT / "ab/nn/nn").mkdir(parents=True, exist_ok=True)
            (OUT / "ab/nn/nn" / f"{name}.py").write_text(code)
        e = json.loads(info.read_text())
        prm = e["eval_args"]["prm"]
        prm = ast.literal_eval(prm) if isinstance(prm, str) else prm
        task, dataset, metric = e["eval_args"]["task"], e["eval_args"]["dataset"], e["eval_args"]["metric"]
        epoch = int(prm.get("epoch", 1))
        f = OUT / "ab/nn/stat/train" / f"{task}_{dataset}_{metric}_{name}" / f"{epoch}.json"
        save_results((task, dataset, metric, name, epoch), str(f), prm)
        n_rec += 1
        rows.append({"name": name, "arm": arm, "network": short(r["nn"]), "run": f"{phase}/{run}", "B": r["B"],
                     "accuracy_pct": round(prm["accuracy"] * 100, 2), "source": "verify" if phase == "verify57" else "screen"})
with open(OUT / "e13_name_map.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"models (distinct code): {len(names)}; training records: {n_rec}; map: {OUT / 'e13_name_map.csv'}")
