"""P11 cell verification (no real training). Usage: python p11_verify.py CELLS_DIR [--real] [--gpu]
Per cell: build (random weights unless --real), parameters and cap, classifier input, forward at 256x256, learn() on 2
tiny batches, optimizer groups (every trainable parameter in exactly one group; lr, weight decay), loss label smoothing,
backbone type; CX: ConvNeXt LayerNorm2d kept and 768 features. --gpu: one learn() at batch 32, 256x256 per cell, peak MiB."""
import importlib.util, sys
from pathlib import Path
import torch, torchvision
_g = torchvision.models.get_model
if "--real" not in sys.argv:
    torchvision.models.get_model = lambda name, weights=None, **kw: _g(name, weights=None, **kw)
CAP = 30_207_483
dev = torch.device("cuda" if "--gpu" in sys.argv else "cpu")
ok = True
for f in sorted(Path(sys.argv[1]).glob("*.py")):
    k = f.stem
    net = opt = None  # free the previous cell before measuring this one's peak
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    try:
        spec = importlib.util.spec_from_file_location(k, f); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        prm = {"lr": 0.01, "momentum": 0.9, "dropout": 0.2}
        torch.manual_seed(0)
        if dev.type == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        net = m.Net((1, 3, 256, 256), (10,), prm, dev)
        n = sum(p.numel() for p in net.parameters())
        net.train_setup(prm)
        opt = net.optimizer
        ids = [id(p) for g in opt.param_groups for p in g["params"]]
        tr = [id(p) for p in net.parameters() if p.requires_grad]
        groups = [(len(g["params"]), sum(p.numel() for p in g["params"]), g["lr"], g.get("weight_decay", 0)) for g in opt.param_groups]
        ls = getattr(net.criterion, "label_smoothing", 0.0)
        b = 32 if dev.type == "cuda" else 2
        s = 256 if dev.type == "cuda" else 128
        class L:
            def __iter__(self):
                for _ in range(2):
                    yield torch.randn(b, 3, s, s), torch.randint(0, 10, (b,))
        net.learn(L())
        out = net.eval()(torch.randn(2, 3, 256, 256).to(dev))
        bm = getattr(getattr(net, "backbone_a", None), "m", None) or getattr(net, "backbone", net)
        bb = type(bm).__name__ + ":" + ",".join(sorted({type(x).__name__ for x in bm.modules() if "Norm" in type(x).__name__}))
        good = (n <= CAP and tuple(out.shape) == (2, 10) and len(ids) == len(set(ids)) and set(ids) == set(tr))
        ok &= good
        peak = f" peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB" if dev.type == "cuda" else ""
        print(f"{k:5s} params {n:>11,} cap {'ok' if n <= CAP else 'OVER'} in {getattr(getattr(net, 'classifier', None), 'in_features', -1):5d} out {tuple(out.shape)} "
              f"groups {groups} label_smoothing {ls} all-params-once {len(ids) == len(set(ids)) and set(ids) == set(tr)} "
              f"backbone {bb}{peak} -> {'OK' if good else 'FAIL'}", flush=True)

    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"{k:5s} ERROR {type(e).__name__}: {str(e)[:200]} -> FAIL", flush=True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
print("VERIFY", "ALL OK" if ok else "FAIL")
