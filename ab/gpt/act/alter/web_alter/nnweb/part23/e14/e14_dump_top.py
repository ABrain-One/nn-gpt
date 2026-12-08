"""Dump code of NN Dataset CIFAR-10 models for the building-block diagnosis (read-only on the DB; CPU only).

Usage (on .56 or .57, venv active, from ~/nn-gpt): CUDA_VISIBLE_DEVICES= nice -n 19 python ~/e13/e14_dump_top.py [OUT.jsonl]
Writes one JSON line per network (default ~/E13_export/dataset_code_epoch1.jsonl):
  group "top"    : the 300 best from-scratch networks at epoch 1 (best record per network)
  group "random" : 300 other from-scratch networks with an epoch-1 record (random, seed 0) = the typical dataset model
  group "orig"   : the 27 E13 networks (their epoch-1 best record)
Fields: group, nn, acc (epoch 1, %), prm, params (Net built on CPU with in_shape (64,3,32,32), out (10,); None if it
fails), code. "From scratch" = code does not match the pretrained heuristic of e14_bar.py.
"""
import ast
import json
import re
import signal
import sys
from pathlib import Path

import torch

import ab.nn.api as api

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "~/E13_export/dataset_code_epoch1.jsonl").expanduser()
OUT.parent.mkdir(parents=True, exist_ok=True)
PRE = re.compile(r"pretrained\s*=\s*True|weights\s*=\s*(?!None\b)[A-Za-z_\"']|get_model\(|load_state_dict_from_url|"
                 r"from_pretrained\(|IMAGENET1K|hub\.load\(")
NETS = ("AirNet AlexNet BagNet BayesianNet-1 ComplexNet ConvNeXt DPN107 DPN131 DPN68 DenseNet EfficientNet FractalNet "
        "GoogLeNet ICNet InceptionV3-1 MNASNet MaxVit MobileNetV2 MobileNetV3 RegNet ResNet ShuffleNet SqueezeNet "
        "SwinTransformer UNet2D VGG VisionTransformer").split()

df = api.data(only_best_accuracy=True, task="img-classification", dataset="cifar-10", metric="acc")
df["acc"] = df.accuracy * 100
e1 = df[df.epoch == 1].sort_values("acc", ascending=False).drop_duplicates("nn")
scr = e1[~e1.nn_code.astype(str).str.contains(PRE)]
top = scr.head(300)
rest = scr.iloc[300:]
rnd = rest.sample(n=min(300, len(rest)), random_state=0)
orig = e1[e1.nn.isin(NETS)]
torch.set_num_threads(4)


def prm_of(p):
    if isinstance(p, dict):
        return p
    try:
        return json.loads(p)
    except Exception:
        return ast.literal_eval(str(p))


def _timeout(signum, frame):
    raise TimeoutError("build > 60 s")


signal.signal(signal.SIGALRM, _timeout)


def params(code, prm):
    signal.alarm(60)
    try:
        g = {"__name__": "m"}
        exec(compile(code, "m", "exec"), g)
        p = {k: prm.get(k, 0.1) for k in g["supported_hyperparameters"]()} | prm
        net = g["Net"]((64, 3, 32, 32), (10,), p, torch.device("cpu"))
        return int(sum(t.numel() for t in net.parameters()))
    except BaseException as e:  # noqa: BLE001 (generated code may raise anything, incl. SystemExit)
        return None if not isinstance(e, KeyboardInterrupt) else sys.exit(1)
    finally:
        signal.alarm(0)


n = 0
with open(OUT, "w") as f:
    for group, sub in (("top", top), ("random", rnd), ("orig", orig)):
        for r in sub.itertuples():
            prm = prm_of(r.prm)
            f.write(json.dumps({"group": group, "nn": r.nn, "acc": round(float(r.acc), 2), "prm": prm,
                                "params": params(str(r.nn_code), prm), "code": str(r.nn_code)}, default=str) + "\n")
            n += 1
        print(f"{group}: {len(sub)} networks, epoch-1 accuracy {sub.acc.min():.2f}-{sub.acc.max():.2f}", flush=True)
print(f"written {n} lines -> {OUT}")
