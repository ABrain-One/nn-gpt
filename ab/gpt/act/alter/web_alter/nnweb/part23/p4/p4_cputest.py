"""P4 CPU test (no training): build A-D, count parameters, run train_setup + learn on 2 tiny batches; show optimizer
groups (lr, weight decay, how many parameters), label smoothing, scheduler and that every parameter is in a group.
Usage: python p4_cputest.py VARIANT_DIR [--real]"""
import importlib.util
import sys

import torch
import torchvision

_g = torchvision.models.get_model
if "--real" not in sys.argv:
    torchvision.models.get_model = lambda name, weights=None, **kw: _g(name, weights=None, **kw)
torch.manual_seed(0)
for k in "ABCD":
    spec = importlib.util.spec_from_file_location(k, f"{sys.argv[1]}/{k}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    prm = {"lr": 0.01, "momentum": 0.9, "dropout": 0.2}
    net = m.Net((1, 3, 256, 256), (10,), prm, torch.device("cpu"))
    n = sum(p.numel() for p in net.parameters())
    net.train_setup(prm)
    groups = [(g["lr"], g.get("weight_decay", 0), sum(p.numel() for p in g["params"])) for g in net.optimizer.param_groups]
    covered = sum(x[2] for x in groups)

    class L:
        def __iter__(self):
            for _ in range(2):
                yield torch.randn(2, 3, 128, 128), torch.randint(0, 10, (2,))

    net.learn(L())
    sched = getattr(net, "_scheduler", None)
    print(f"{k}: params {n:,}; groups (lr, wd, n) {groups}; all params in groups {covered == n}; "
          f"label_smoothing {net.criterion.label_smoothing}; scheduler {type(sched).__name__ if sched else None}; "
          f"TOTAL_EPOCHS {getattr(m, 'TOTAL_EPOCHS', None)}", flush=True)
