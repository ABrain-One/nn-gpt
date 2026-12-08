"""PC1: run the lab's accuracy predictor on trainings whose 50-epoch outcome we already know (no training).

Usage (on .58, from ~/nn-gpt with its venv, PYTHONPATH=~/nn-gpt): python pc1_predict.py IN_DIR OUT.csv [fraction]
IN_DIR holds the copied folders E13b_qwen38_50epochs_stage1_size-controlled_4nets/<arm>/synth_nn/B*/ and
E18L_ladder_50epochs_3x/<run>/synth_nn/B*/, each with new_nn.py and training_summary.json (LEMUR's per-epoch history).
For every training: inputs as the predictor expects them (task, dataset, metric from the history; test accuracy after
epochs 1 and 2 in percent; the model code, from which predict_best_accuracy computes its 5 zero-cost proxies; the
training hyperparameters as prm, used only for that computation). The call is the lab's own
ab.gpt.act.acc_predictor.infer.predict_best_accuracy (nn-gpt 9969b039, unchanged; deterministic, greedy decoding).
Actual outcome: best test accuracy over the 50 epochs and its epoch, from the same history (epoch_details).
Writes one CSV row per training. Refuses to overwrite OUT.csv.
Amendment 1 (22 Nov 15:45, before any prediction): torchao is hidden from importlib.util.find_spec in this process
only. The nn-gpt venv has torchao 0.15.0, and peft 0.21.0 refuses torchao < 0.16 when it loads the LoRA adapter
(ImportError in peft.import_utils.is_torchao_available). Hidden, peft and transformers treat torchao as absent; the
predictor does not use torchao (it loads in 4-bit with bitsandbytes). Nothing is installed or changed in the venv.
Amendment 2 (22 Nov 15:50, after run A): optional third argument "fraction" gives the epoch accuracies as fractions
(0-1) instead of percent. Run A (percent, as the current preprocess.py builds training data) returned predictions of
0.81-0.86, i.e. on the fraction scale, so the published checkpoint was evidently trained on fractions; run B tests it
with inputs on that scale. Everything else unchanged.
"""
import importlib.util as _iu

_find_spec = _iu.find_spec
_iu.find_spec = lambda name, *a, **k: None if name == "torchao" or name.startswith("torchao.") else _find_spec(name, *a, **k)

import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

IN, OUT = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
SCALE = 0.01 if len(sys.argv) > 3 and sys.argv[3] == "fraction" else 1.0
if OUT.exists():
    sys.exit(f"{OUT} exists")
from ab.gpt.act.acc_predictor import config, infer  # noqa: E402  (after the arg check: the import loads unsloth)

PRM_KEYS = ("lr", "batch", "momentum", "dropout", "transform", "epoch")
rows = []
for f in sorted(IN.glob("*/*/synth_nn/B*/training_summary.json")):
    d = f.parent
    exp = "E13b" if f.parts[-5].startswith("E13b") else "E18L"
    run = f.parts[-4]
    ts = json.loads(f.read_text())
    cfg, hp = ts["config"], ts["hyperparameters"]
    ep = {e["epoch"]: e["test_accuracy"] * 100 for e in ts["epoch_details"]}
    if 1 not in ep or 2 not in ep:
        print(f"skip {d}: no epoch 1/2", flush=True)
        continue
    best_epoch = max(ep, key=lambda k: (ep[k], -k))
    prm = {k: hp[k] for k in PRM_KEYS if k in hp}
    t0 = time.time()
    pred, pred_ep = infer.predict_best_accuracy(task=cfg["task"], dataset=cfg["dataset"], metric=cfg["metric"],
                                                nn_code=(d / "new_nn.py").read_text(), epoch_1_accuracy=ep[1] * SCALE,
                                                epoch_2_accuracy=ep[2] * SCALE, prm=prm)
    group = cfg["model"].split("-")[0] if exp == "E13b" else run
    rows.append({"exp": exp, "group": group, "arm": run if exp == "E13b" else "", "folder": str(d.relative_to(IN)),
                 "epochs": len(ep), "e1": round(ep[1], 2), "e2": round(ep[2], 2), "actual_best": round(ep[best_epoch], 2),
                 "actual_best_epoch": best_epoch, "pred_best": round(float(pred), 2), "pred_best_epoch": int(pred_ep),
                 "seconds": round(time.time() - t0, 1)})
    print(f"{len(rows):2d} {exp} {group:16s} {rows[-1]['arm']:8s} done ({rows[-1]['seconds']} s)", flush=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} trainings -> {OUT}; proxies {config.ACTIVE_PROXY_NAMES}, use_zero_cost_proxies "
      f"{config.USE_ZERO_COST_PROXIES}, use_source_code {config.USE_SOURCE_CODE}, input scale {SCALE}")
