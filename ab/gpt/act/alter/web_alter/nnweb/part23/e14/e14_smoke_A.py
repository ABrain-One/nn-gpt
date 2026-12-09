"""Smoke test of the Gate 1 amendment code on CPU, self-contained (the nn-gpt on .57 has no smoke module).

Usage (on .57, venv active, from ~/nn-gpt): CUDA_VISIBLE_DEVICES= nice -n 19 python ~/e13/e14_smoke_A.py ~/e13/gate1_A
For each transplanted candidate and the record model: build Net as LEMUR does, Net(in_shape, out_shape, prm, device)
with in_shape (N, C, H, W) = (64, 3, 32, 32) (CIFAR-10, norm_32_flip) and out_shape (10,), call train_setup(prm),
run learn() on 2 random batches of 8 (forward, backward, AdamW step), then one forward in eval mode and check the
output shape (4, 10). Prints the optimizer type. No GPU, no data, nothing written.
"""
import importlib.util
import sys
import traceback
from pathlib import Path

import torch

ADIR = Path(sys.argv[1]).expanduser()
R = {"lr": 0.002, "momentum": 0.75, "batch": 64, "transform": "norm_32_flip", "dropout": 0.1, "epoch": 1}
files = sorted(ADIR.glob("*.py")) + sorted(Path("~/E13_export/bar_models").expanduser().glob("GenFractalNet-*.py"))
dev = torch.device("cpu")
torch.manual_seed(0)
bad = 0
for f in files:
    try:
        spec = importlib.util.spec_from_file_location(f"m_{f.stem.replace('-', '_')}", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        prm = {k: R.get(k, 0.1) for k in mod.supported_hyperparameters()} | R
        net = mod.Net((64, 3, 32, 32), (10,), prm, dev)
        net.train_setup(prm)
        data = [(torch.randn(8, 3, 32, 32), torch.randint(0, 10, (8,))) for _ in range(2)]
        net.learn(data)
        net.eval()
        with torch.no_grad():
            out = net(torch.randn(4, 3, 32, 32))
        assert tuple(out.shape) == (4, 10), f"output shape {tuple(out.shape)}"
        print(f"{f.name:52s} OK  optimizer {type(net.optimizer).__name__}  params {sum(p.numel() for p in net.parameters()):,}")
    except Exception as e:
        bad += 1
        print(f"{f.name:52s} FAIL {type(e).__name__}: {e}")
        traceback.print_exc(limit=2)
print("ALL OK" if not bad else f"{bad} not OK")
