"""E21: the lab's accuracy predictor on every trained folder of one session (no training).

Usage (on .58, from ~/nn-gpt with its venv, PYTHONPATH=~/nn-gpt): python e21_predict.py SESSION_DIR OUT.csv
For every SESSION_DIR/<run>/synth_nn/B*/: the test accuracy after epochs 1 and 2 (training_summary.json), given to
ab.gpt.act.acc_predictor.infer.predict_best_accuracy (nn-gpt 9969b039, unchanged) AS FRACTIONS (PC1 Amendment 2: the
published checkpoint expects and returns fractions), with the model code and its settings; the prediction is
multiplied by 100 (unless it is already above 1.5). Logs show no accuracies. torchao is hidden from importlib.util.find_spec in this process (PC1 Amendment 1). Folders without a
2-epoch history get a row with the error (error.txt) and no prediction. Writes OUT.csv; refuses to overwrite.
"""
import importlib.util as _iu

_find_spec = _iu.find_spec
_iu.find_spec = lambda name, *a, **k: None if name == "torchao" or name.startswith("torchao.") else _find_spec(name, *a, **k)

import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

S, OUT = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
if OUT.exists():
    sys.exit(f"{OUT} exists")
from ab.gpt.act.acc_predictor import infer  # noqa: E402

rows = []
for run in (S / "run_order.txt").read_text().split():
    for d in sorted((S / run / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
        r = {"run": run, "B": d.name[1:], "folder": str(d), "e1": "", "e2": "", "pred": "", "pred_epoch": "", "error": ""}
        f = d / "training_summary.json"
        ts = json.loads(f.read_text()) if f.is_file() else None
        ep = {e["epoch"]: e["test_accuracy"] for e in ts["epoch_details"]} if ts else {}
        if 1 in ep and 2 in ep:
            over = json.loads((d / "prm_override.json").read_text())
            p, pe = infer.predict_best_accuracy(task="img-classification", dataset="cifar-10", metric="acc",
                                                nn_code=(d / "new_nn.py").read_text(), epoch_1_accuracy=ep[1],
                                                epoch_2_accuracy=ep[2], prm=over)
            r.update(e1=round(ep[1] * 100, 2), e2=round(ep[2] * 100, 2), pred=round(float(p) * 100 if float(p) <= 1.5 else float(p), 2), pred_epoch=int(pe))
        else:
            e = d / "error.txt"
            r["error"] = (e.read_text()[:200].replace("\n", " ") if e.is_file() else "no 2-epoch history")
        rows.append(r)
        print(f"{run} B{r['B']}: " + ("predicted" if r["pred"] != "" else "no prediction"), flush=True)  # no numbers in logs
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} trainings -> {OUT}")
