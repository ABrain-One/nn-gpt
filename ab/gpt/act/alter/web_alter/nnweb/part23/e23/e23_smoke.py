"""E22 smoke test of one generated model (run as a subprocess; prints one JSON line).

Usage: python e23_smoke.py MODEL.py PRM_JSON
Builds Net((1, 3, 32, 32), (10,), prm, device) with the base's settings (PRM_JSON) plus 0.1 for every other declared
hyperparameter, runs its own train_setup and learn on 2 random batches of 8 images at 32 x 32, then one forward pass in
eval mode; checks the output shape (8, 10) and finite values; counts parameters. GPU, or CPU on out-of-memory.
"""
import importlib.util
import json
import sys
import time
import traceback

import torch


def run(dev):
    spec = importlib.util.spec_from_file_location("m", sys.argv[1])
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    base = json.loads(sys.argv[2])
    prm = {k: base.get(k, 0.1) for k in m.supported_hyperparameters()} | {k: v for k, v in base.items() if k != "transform"} | {"epoch": 1}
    net = m.Net((1, 3, 32, 32), (10,), prm, dev)
    net.to(dev)
    net.train_setup(prm)
    x = torch.randn(8, 3, 32, 32)
    y = torch.randint(0, 10, (8,))
    net.learn([(x, y), (x, y)])
    net.eval()
    with torch.no_grad():
        out = net(x.to(dev))
    if tuple(out.shape) != (8, 10):
        raise ValueError(f"output shape {tuple(out.shape)}, expected (8, 10)")
    if not torch.isfinite(out).all():
        raise ValueError("output contains NaN or inf")
    return sum(p.numel() for p in net.parameters()), sum(p.numel() for p in net.parameters() if p.requires_grad)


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
    res.update(ok=True, params=n, trainable=nt)
except Exception as e:  # noqa: BLE001
    tb = traceback.format_exc().strip().splitlines()
    where = [l.strip() for l in tb if l.strip().startswith('File "') and "/m" not in l[:0]][-2:]
    res["error"] = (f"{type(e).__name__}: {e}"[:1000] + " | at: " + " / ".join(where))[:1500]
res["seconds"] = round(time.time() - t0, 1)
print("SMOKE " + json.dumps(res))
