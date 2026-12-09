"""E18 deep design diagnosis WITHOUT accuracies. Reads only gen/ folders (new_nn.py, attempts.json, full_output.txt),
the parents' CODE (never their accuracies) and the prompt library's code. Never reads eval_info.json, screen or verify.

Usage (on .56, venv, CPU): nice -n 19 python e18_deep.py OUT.csv BASE.py LIB.json LABEL=DIR [LABEL=DIR ...]
  DIR = a folder with gen/r*_s3/synth_nn/B*/ and parents_r*.json (E17 root or an E18 generation)
Per passed design (built on the CPU at 1x3x32x32 with forward hooks): parameters, conv layers, depthwise convs,
multiply-adds (convs and linears), widths (out-channels of convs), number of resolution halvings and final resolution;
MinHash similarity to the base, to each library model and to the parents of its round; block set (as e18_diag.py);
smoke attempts. Per folder and per round: medians, within-group diversity (mean pairwise MinHash and mean pairwise
Jaccard of block sets). Writes one CSV row per design (no accuracy) to OUT.csv.
"""
import csv
import importlib.util
import itertools
import json
import re
import statistics as st
import sys
import warnings
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path.home() / "e15"))
import e15_mh as mh  # noqa: E402

torch.set_num_threads(2)
warnings.filterwarnings("ignore")
OUT = Path(sys.argv[1]).expanduser()
if OUT.exists():
    sys.exit(f"{OUT} exists")
BASE = Path(sys.argv[2]).expanduser().read_text()
LIBTXT = next(iter(json.load(open(Path(sys.argv[3]).expanduser())).values()))
LIB = re.findall(r"<nn>\n(.*?)\n</nn>", LIBTXT, re.S)[:4]
SIG = lambda s: mh.signature(s)  # noqa: E731
SIM = lambda a, b: float(mh.similarity(a, b[None, :])[0])  # noqa: E731
BSIG, LSIG = SIG(BASE), [SIG(c) for c in LIB]
BLOCKS = {"depthwise": r"groups\s*=", "gate": r"sigmoid", "se": r"(AdaptiveAvgPool2d|adaptive_avg_pool2d)[\s\S]{0,400}sigmoid",
          "attention": r"MultiheadAttention|softmax|einsum", "gelu": r"GELU|gelu\(", "silu": r"SiLU|silu\(|Hardswish",
          "droppath": r"DropPath|drop_path|stochastic", "fractal": r"stack\([^)]*\)\s*\.mean\(|Fractal",
          "maxpool": r"MaxPool2d|max_pool2d", "batchnorm": r"BatchNorm2d", "ln_gn": r"LayerNorm|GroupNorm",
          "residual": r"\+\s*(identity|shortcut|residual|skip|x)\b|\+=", "concat": r"torch\.cat\("}


def blockset(src):
    return frozenset(b for b, p in BLOCKS.items() if re.search(p, src))


def measure(src):
    """Build on the CPU and count with forward hooks (the same import the smoke test does)."""
    f = Path("/tmp/e18_deep_m.py")
    f.write_text(src)
    spec = importlib.util.spec_from_file_location("m", f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    prm = {k: 0.1 for k in m.supported_hyperparameters()} | {"lr": 0.002, "momentum": 0.75, "dropout": 0.2,
                                                              "batch": 2, "transform": "norm_32_flip", "epoch": 1}
    net = m.Net((1, 3, 32, 32), (10,), prm, torch.device("cpu")).eval()
    st_ = {"convs": 0, "dw": 0, "macs": 0, "widths": [], "res": []}

    def hook(mod, inp, out):
        if isinstance(mod, nn.Conv2d) and torch.is_tensor(out):
            st_["convs"] += 1
            st_["dw"] += mod.groups > 1 and mod.groups == mod.in_channels
            k = mod.kernel_size[0] * mod.kernel_size[1]
            st_["macs"] += out.shape[2] * out.shape[3] * k * mod.in_channels // mod.groups * mod.out_channels
            st_["widths"].append(mod.out_channels)
            st_["res"].append(out.shape[2])
        elif isinstance(mod, nn.Linear) and torch.is_tensor(out):
            st_["macs"] += mod.in_features * mod.out_features
    hs = [x.register_forward_hook(hook) for x in net.modules()]
    with torch.no_grad():
        net(torch.zeros(1, 3, 32, 32))
    for h in hs:
        h.remove()
    res = st_["res"]
    halvings = sum(1 for a, b in zip(res, res[1:]) if b < a)
    return {"params": sum(p.numel() for p in net.parameters()), "convs": st_["convs"], "dw_convs": st_["dw"],
            "mmacs": round(st_["macs"] / 1e6, 1), "max_width": max(st_["widths"], default=0),
            "n_widths": len(set(st_["widths"])), "halvings": halvings, "final_res": res[-1] if res else None}


def last_smoke(d):
    try:
        sm = [a for a in json.loads((d / "attempts.json").read_text()) if a.get("stage") == "smoke"]
    except (OSError, ValueError):
        return None, 0
    return (sm[-1] if sm else None), len(sm)


rows, groups = [], {}
ref = {"base": measure(BASE)}
print("base:", ref["base"])
for arg in sys.argv[4:]:
    label, root = arg.split("=", 1)
    root = Path(root).expanduser()
    for d in sorted(root.glob("gen/r*_s3/synth_nn/B*"), key=lambda p: (p.parts[-3], int(p.name[1:]))):
        if not (d / "new_nn.py").is_file():
            continue
        s, n_smoke = last_smoke(d)
        if not (s and s.get("ok")):
            continue
        rnd = int(re.search(r"r(\d+)_s3", str(d)).group(1))
        src = (d / "new_nn.py").read_text(errors="replace")
        sig = SIG(src)
        par = root / f"parents_r{rnd}.json"
        pcodes = [p["code"] for p in json.load(open(par))] if par.is_file() and rnd > 1 else []
        row = {"label": label, "round": rnd, "B": d.name, "smoke_attempts": n_smoke,
               "sim_base": round(SIM(sig, BSIG), 3),
               "sim_lib_max": round(max(SIM(sig, x) for x in LSIG), 3),
               "lib_closest": 1 + max(range(len(LSIG)), key=lambda i: SIM(sig, LSIG[i])),
               "sim_parent_max": round(max((SIM(sig, SIG(c)) for c in pcodes), default=float("nan")), 3),
               "blocks": " ".join(sorted(blockset(src)))}
        try:
            row.update(measure(src))
        except Exception as e:  # noqa: BLE001
            row["build_error"] = type(e).__name__
        rows.append(row)
        groups.setdefault(label, []).append((row, sig, blockset(src)))


def jac(a, b):
    return len(a & b) / max(1, len(a | b))


def summary(name, items):
    rs = [r for r, _, _ in items]
    med = lambda k: st.median([r[k] for r in rs if isinstance(r.get(k), (int, float)) and r[k] == r[k]])  # noqa: E731
    pairs = list(itertools.combinations(items, 2))
    dmh = st.mean(SIM(a[1], b[1]) for a, b in pairs) if pairs else float("nan")
    djc = st.mean(jac(a[2], b[2]) for a, b in pairs) if pairs else float("nan")
    try:
        pm = med("sim_parent_max")
    except st.StatisticsError:
        pm = float("nan")
    print(f"  {name:12s} n {len(rs):2d} | params {med('params') / 1e6:5.2f}M convs {med('convs'):5.1f} "
          f"dw {med('dw_convs'):4.1f} MMACs {med('mmacs'):6.1f} maxW {med('max_width'):5.0f} halvings "
          f"{med('halvings'):3.1f} | sim base {med('sim_base'):.2f} lib {med('sim_lib_max'):.2f} parent {pm:.2f} | "
          f"within: code {dmh:.2f} blocks {djc:.2f} | attempts {med('smoke_attempts'):.1f}")


for label, items in groups.items():
    print(f"\n=== {label}")
    summary("all", items)
    for rnd in sorted({r["round"] for r, _, _ in items}):
        summary(f"round {rnd}", [x for x in items if x[0]["round"] == rnd])
    lib = [x[0]["lib_closest"] for x in items]
    print("  closest library model (share): " + ", ".join(f"M{i} {100 * lib.count(i) / len(lib):.0f}%" for i in range(1, 5)))
    bs = {}
    for _, _, b in items:
        bs[b] = bs.get(b, 0) + 1
    print(f"  distinct block sets: {len(bs)}; most common: " + "; ".join(
        f"{n}x [{' '.join(sorted(b))}]" for b, n in sorted(bs.items(), key=lambda kv: -kv[1])[:3]))
keys = sorted({k for r in rows for k in r})
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
print(f"\n{len(rows)} designs -> {OUT}")
