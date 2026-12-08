"""P3 CPU test (no training): build the record and V1-V5, count parameters, check BN mode and running statistics after
one learn() call on 2 tiny batches, check the semantic head (V2, V5) against the fixed mapping.
Usage: python p3_cputest.py RECORD_97.py VARIANT_DIR [--real]   (--real: torchvision ImageNet weights, as in training)"""
import importlib.util
import sys

import torch
import torchvision

_g = torchvision.models.get_model
if "--real" not in sys.argv:  # container test without downloads: random weights, same structure
    torchvision.models.get_model = lambda name, weights=None, **kw: _g(name, weights=None, **kw)
torch.manual_seed(0)
for k in ["record"] + [f"V{i}" for i in range(1, 6)]:
    f = sys.argv[1] if k == "record" else f"{sys.argv[2]}/{k}.py"
    spec = importlib.util.spec_from_file_location(k, f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    prm = {"lr": 0.01, "momentum": 0.9, "dropout": 0.2}
    net = m.Net((1, 3, 256, 256), (10,), prm, torch.device("cpu"))
    n = sum(p.numel() for p in net.parameters())
    nt = sum(p.numel() for p in net.parameters() if p.requires_grad)
    head = ""
    if hasattr(m, "imagenet_head_10"):
        wa, ba = m.imagenet_head_10("efficientnet_b3")
        wb, bb = m.imagenet_head_10("efficientnet_b1")
        okw = torch.equal(net.classifier.weight.detach(), torch.cat([wa, wb], 1))
        okb = torch.allclose(net.classifier.bias.detach(), ba + bb)
        head = f" semantic head as mapped: {okw and okb} (deer row zero: {bool((net.classifier.weight[4] == 0).all())})"
    net.train_setup(prm)
    net.train()
    bns = [x for x in net.modules() if isinstance(x, torch.nn.modules.batchnorm._BatchNorm)]
    bn_train = sum(x.training for x in bns)
    before = bns[0].running_mean.clone()

    class L:
        def __iter__(self):
            for _ in range(2):
                yield torch.randn(2, 3, 128, 128), torch.randint(0, 10, (2,))

    net.learn(L())
    changed = not torch.equal(before, bns[0].running_mean)
    out = net.eval()(torch.randn(2, 3, 256, 256))
    print(f"{k}: params {n:,} trainable {nt:,} classifier_in {net.classifier.in_features} BN in train mode "
          f"{bn_train}/{len(bns)} running stats changed {changed} out {tuple(out.shape)}{head}", flush=True)
