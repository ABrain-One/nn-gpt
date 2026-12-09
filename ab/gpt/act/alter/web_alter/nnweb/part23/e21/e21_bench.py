"""E21 backbone catalog (no training): which torchvision backbones work in the record's connector, and what they cost.

Usage (on .58, ~/nn-gpt venv, GPU): python e21_bench.py RECORD.py OUT.json
For every torchvision classification model whose DEFAULT ImageNet weights need at most 12 GFLOPs (pre-filter fixed in
E21_protocol.md; the largest models cannot be trained for 50 epochs on one 4090), with the record's own TorchVision
wrapper (record_97.py, md5 37e8bbd4, imported unchanged) and DEFAULT weights:
  - role A: the wrapper's output after adaptive_pool_flatten must be a 2-D feature matrix; its width is stored;
  - role B: the output (unsqueezed to 4-D as the record's forward does) gives curr_ch, the channel count the record's
    FractalUnits receive;
  - cost: forward + backward of the wrapper on a batch of 32 images at 256 x 256 in train mode (3 warm-up and 10 timed
    steps), milliseconds per step and peak GPU memory.
The record itself (rendered B3 + B1, identical to record_97.py) is timed the same way as a whole Net; its step time is
the reference for the cost limit (estimated pair time t_A + t_B <= 3 x the record's step time; checked again on the
real pair before screening). ImageNet top-1 from the torchvision weight metadata is stored for the report only; the
prompts never show it. Writes OUT.json; refuses to overwrite.
"""
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

import torch
import torchvision

REC, OUT = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
if OUT.exists():
    sys.exit(f"{OUT} exists")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e21_render as R  # noqa: E402

SRC = R.template(REC)
spec = importlib.util.spec_from_file_location("record97", REC)
rec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rec)
GFLOPS_MAX = 12.0
B, S = 32, 256
TEST = bool(__import__("os").environ.get("E21_BENCH_TEST"))  # container test only: CPU, no weights, tiny inputs
dev = torch.device("cpu" if TEST else "cuda")
if TEST:
    B, S = 2, 64
    _gm = torchvision.models.get_model
    torchvision.models.get_model = lambda n, weights=None, **k: _gm(n, weights=None, **k)
    torch.cuda.synchronize = lambda *a: None
    torch.cuda.reset_peak_memory_stats = lambda *a: None
    torch.cuda.max_memory_allocated = lambda *a: 0
    torch.cuda.empty_cache = lambda *a: None
    torch.cuda.get_device_name = lambda *a: "cpu-test"


def step_time(module, extract):
    x = torch.randn(B, 3, S, S, device=dev)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for i in range(13):
        t0 = time.perf_counter()
        out = extract(module(x))
        out.float().sum().backward()
        torch.cuda.synchronize()
        if i >= 3:
            ts.append(time.perf_counter() - t0)
        module.zero_grad(set_to_none=True)
    return 1000 * sorted(ts)[len(ts) // 2], torch.cuda.max_memory_allocated() / 2 ** 20


cat = {"_meta": {"batch": B, "size": S, "gflops_max": GFLOPS_MAX, "torch": torch.__version__,
                 "torchvision": torchvision.__version__, "gpu": torch.cuda.get_device_name(0)}}
# reference: the whole record Net
ns = {}
exec(compile(SRC, "record97_net", "exec"), ns)  # noqa: S102  (the record's own code)
prm = {"lr": 0.01, "momentum": 0.9, "dropout": 0.2}
net = ns["Net"]((1, 3, 32, 32), (10,), prm, dev).to(dev).train()  # its classifier is created after .to(); LEMUR moves it in train_setup
t_rec, m_rec = step_time(net, lambda o: o)
cat["_meta"].update(record_step_ms=round(t_rec, 1), record_peak_mib=round(m_rec),
                    record_params=sum(p.numel() for p in net.parameters()))
print(f"record Net: {t_rec:.1f} ms/step, peak {m_rec:.0f} MiB, {cat['_meta']['record_params']:,} params", flush=True)
del net
torch.cuda.empty_cache()

NAMES = torchvision.models.list_models(module=torchvision.models)
if TEST:
    NAMES = ["efficientnet_b1", "resnet18", "vit_b_16", "swin_t", "regnet_y_128gf"]
for name in NAMES:
    w = torchvision.models.get_model_weights(name).DEFAULT
    meta = w.meta
    row = {"params": meta.get("num_params"), "gflops": meta.get("_ops"), "weights": str(w).split(".")[-1],
           "imagenet_top1": meta.get("_metrics", {}).get("ImageNet-1K", {}).get("acc@1")}
    if (row["gflops"] or 1e9) > GFLOPS_MAX:
        row["skip"] = f"over {GFLOPS_MAX} GFLOPs"
        cat[name] = row
        continue
    try:
        m = rec.TorchVision(name, in_channels=3).to(dev).train()
        with torch.no_grad():
            o = m(torch.zeros(2, 3, S, S, device=dev))
        fa = rec.adaptive_pool_flatten(o)
        row["ok_a"] = fa.dim() == 2
        row["dim_a"] = int(fa.shape[1])
        ob = o.unsqueeze(-1).unsqueeze(-1) if o.dim() == 2 else o
        row["ok_b"] = ob.dim() == 4
        row["channels_b"] = int(ob.shape[1])
        row["out_shape"] = list(o.shape)
        t, mem = step_time(m, rec.adaptive_pool_flatten)
        row["step_ms"], row["peak_mib"] = round(t, 1), round(mem)
    except Exception as e:  # noqa: BLE001
        row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        row["trace"] = traceback.format_exc()[-600:]
    finally:
        m = None
        torch.cuda.empty_cache()
    cat[name] = row
    print(f"{name:22s} " + (row.get("error") or f"A {row.get('ok_a')} B {row.get('ok_b')} ch {row.get('channels_b')} "
                                               f"{row.get('step_ms')} ms {row.get('peak_mib')} MiB"), flush=True)
OUT.write_text(json.dumps(cat, indent=1))
print(f"{sum(1 for k, v in cat.items() if k != '_meta' and 'step_ms' in v)} backbones measured -> {OUT}")
