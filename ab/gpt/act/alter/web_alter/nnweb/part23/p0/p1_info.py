"""P1 preparation, read-only (CPU, no training): sizes of the record and of the strongest pretrained dataset models,
the transforms LEMUR offers, torchvision version. Usage (on .57, venv): nice -n 19 python p1_info.py"""
import importlib.util
import os
import re
import tempfile
from pathlib import Path

import torch
import torchvision
import ab.nn as abnn
import ab.nn.api as api

torch.set_num_threads(2)
print("torch", torch.__version__, "torchvision", torchvision.__version__)
tdir = Path(abnn.__file__).parent / "transform"
print("transforms:", sorted(p.stem for p in tdir.glob("*.py") if not p.stem.startswith("_")))
df = api.data(task="img-classification", dataset="cifar-10", metric="acc")
e1 = df[df.epoch == 1].sort_values("accuracy", ascending=False).drop_duplicates("nn")
print("epoch-1 networks", len(e1), "above 0.96:", int((e1.accuracy > 0.96).sum()))
fam = e1.nn.str.replace(r"-[0-9a-f]{32}$", "", regex=True)
print("families of the top 200:", fam.head(200).value_counts().head(12).to_dict())


def params(code):
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "m.py"
        f.write_text(code)
        spec = importlib.util.spec_from_file_location("m", f)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        prm = {k: 0.1 for k in m.supported_hyperparameters()} | {"lr": 0.01, "momentum": 0.9, "dropout": 0.2,
                                                                  "batch": 2, "transform": "norm_256_flip", "epoch": 1}
        net = m.Net((1, 3, 256, 256), (10,), prm, torch.device("cpu"))
        return sum(p.numel() for p in net.parameters())


seen = set()
for r in e1.head(40).itertuples():
    f = re.sub(r"-[0-9a-f]{32}$", "", r.nn)
    bb = sorted(set(re.findall(r'"([a-z0-9_]+)"', str(r.nn_code))) & set(torchvision.models.list_models()))
    key = (f, tuple(bb))
    if key in seen:
        continue
    seen.add(key)
    try:
        n = params(str(r.nn_code))
    except Exception as e:  # noqa: BLE001
        n = f"build failed: {type(e).__name__}"
    print(f"{r.accuracy:.4f} {r.nn} backbones {bb} params {n} prm {r.prm}")
    if len(seen) >= 8:
        break
