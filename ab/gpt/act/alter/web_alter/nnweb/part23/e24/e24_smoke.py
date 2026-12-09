"""E24 smoke test of one generated model (run as a subprocess; prints one JSON line).

Usage: python e24_smoke.py MODEL.py
Builds Net((1, 3, 256, 256), (10,), prm, device) with the record's settings (lr 0.01, momentum 0.9, dropout 0.2), runs
train_setup once and learn twice (two "epochs") on 4 random batches of 8 images at 256 x 256, then one forward pass in
eval mode; checks the output shape (8, 10) and finite values; counts parameters right after construction (so an EMA
copy made in train_setup does not count); reports the seconds of the second
learn call (cost of the recipe). GPU if available, CPU if the GPU runs out of memory.
"""
import importlib.util
import json
import sys
import time
import traceback

import torch

LEARN_S = None


def run(dev):
    spec = importlib.util.spec_from_file_location("m", sys.argv[1])
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    prm = {"lr": 0.01, "momentum": 0.9, "dropout": 0.2}
    net = m.Net((1, 3, 256, 256), (10,), prm, dev)
    net.to(dev)
    n_params = sum(p.numel() for p in net.parameters())
    net.train_setup(prm)
    x = torch.randn(8, 3, 256, 256)
    y = torch.randint(0, 10, (8,))
    batches = [(x, y)] * 4
    net.learn(batches)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.time()
    net.learn(batches)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    global LEARN_S
    LEARN_S = time.time() - t1
    net.eval()
    with torch.no_grad():
        out = net(x.to(dev))
    if tuple(out.shape) != (8, 10):
        raise ValueError(f"output shape {tuple(out.shape)}, expected (8, 10)")
    if not torch.isfinite(out).all():
        raise ValueError("output contains NaN or inf")
    return n_params, sum(p.numel() for p in net.parameters() if p.requires_grad)


t0 = time.time()
res = {"ok": False}
try:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        n, nt = run(dev)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        n, nt = run(torch.device("cpu"))
        res["cpu_fallback"] = True
    res.update(ok=True, params=n, trainable=nt, learn_seconds=round(LEARN_S, 3))
except Exception as e:  # noqa: BLE001
    tb = traceback.format_exc().strip().splitlines()
    where = [l.strip() for l in tb if l.strip().startswith('File "') and "/m" not in l[:0]][-2:]
    res["error"] = (f"{type(e).__name__}: {e}"[:1000] + " | at: " + " / ".join(where))[:1500]
res["seconds"] = round(time.time() - t0, 1)
print("SMOKE " + json.dumps(res))
