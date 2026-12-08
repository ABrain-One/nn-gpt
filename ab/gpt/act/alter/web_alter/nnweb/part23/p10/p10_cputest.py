"""P10 CPU test: build R, A, S (random weights unless --real), count parameters, one forward pass at 256x256 and one
learn() step on 2 tiny batches. Usage: python p10_cputest.py CELLS_DIR [--real]"""
import importlib.util, sys
import torch, torchvision
_g = torchvision.models.get_model
if "--real" not in sys.argv:
    torchvision.models.get_model = lambda name, weights=None, **kw: _g(name, weights=None, **kw)
torch.manual_seed(0)
for k in ("R", "A", "S"):
    spec = importlib.util.spec_from_file_location(k, f"{sys.argv[1]}/{k}.py"); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    prm = {"lr": 0.01, "momentum": 0.9, "dropout": 0.2}
    net = m.Net((1, 3, 256, 256), (10,), prm, torch.device("cpu"))
    n = sum(p.numel() for p in net.parameters())
    net.train_setup(prm)
    class L:
        def __iter__(self):
            for _ in range(2):
                yield torch.randn(2, 3, 128, 128), torch.randint(0, 10, (2,))
    net.learn(L())
    out = net.eval()(torch.randn(2, 3, 256, 256))
    print(f"{k}: params {n:,} classifier_in {net.classifier.in_features} out {tuple(out.shape)} cap_ok {n <= 30_207_483}", flush=True)
