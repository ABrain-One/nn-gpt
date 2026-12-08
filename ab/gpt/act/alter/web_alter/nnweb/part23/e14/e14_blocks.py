"""Building-block diagnosis (E14, post hoc, no training): which building blocks do the strongest NN Dataset models use,
and which ones does the LLM propose?

Usage: python3 e14_blocks.py DATASET_JSONL E13_DIR ARCH_DIR OUT_DIR
  DATASET_JSONL  dataset_code_epoch1.jsonl (e14_dump_top.py): groups top (300 best from-scratch at epoch 1), random (300),
                 orig (the 27 E13 networks)
  E13_DIR        E13 export (generated_code.jsonl, generated_models.csv, screen_trainings.csv, candidates/<net>/original.py)
  ARCH_DIR       extracted E9/E10/E12 code archives (generation/*/synth_nn/B*/new_nn.py + original_*.py)
Static features only (regex on code without comments/strings is not needed: patterns are code-specific), no model is
built. Writes OUT_DIR/blocks_per_model.csv and OUT_DIR/blocks_summary.txt:
  1. prevalence (%) of each feature per group (dataset top-50 / top-300 / random / E13 originals; LLM outputs by
     experiment and arm);
  2. for LLM outputs: % of models that ADD a feature absent from their original, and % that REMOVE one present;
  3. E13 screen (1 epoch): mean accuracy of models with vs without each feature (descriptive).
"""
import csv
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

DS, E13, ARCH, OUT = (Path(a).expanduser() for a in sys.argv[1:5])
OUT.mkdir(parents=True, exist_ok=True)

F = {  # feature: regex (search in code)
    "depthwise_conv": r"groups\s*=\s*(?!1\b)(?!1\))[A-Za-z_(]",
    "pointwise_1x1": r"kernel_size\s*=\s*1\b|Conv2d\([^()]*?,[^()]*?,\s*1\s*[,)]",
    "residual_add": r"\+=\s*(identity|shortcut|residual|skip|x\b)|\+\s*(self\.)?(shortcut|downsample|skip|residual)\b|"
                    r"\+\s*identity\b|out\s*\+\s*x\b|x\s*\+\s*self\.",
    "concat_dense": r"torch\.cat\(",
    "mean_join_fractal": r"stack\([^)]*\)\s*\.mean\(|Fractal",
    "squeeze_excite": r"[Ss]queeze|\bSE[A-Z_a-z]*\b|ChannelAttention|\bECA",
    "self_attention": r"MultiheadAttention|scaled_dot_product_attention|softmax\(\s*[^)]*dim\s*=\s*-1|\bqkv\b",
    "inverted_residual": r"InvertedResidual|expand_ratio|MBConv|expand_conv|expansion_factor",
    "drop_path": r"DropPath|drop_path|stochastic_depth|StochasticDepth",
    "batchnorm": r"BatchNorm2d",
    "layernorm": r"LayerNorm",
    "groupnorm": r"GroupNorm",
    "relu": r"ReLU\b|F\.relu\(|relu\(",
    "gelu": r"GELU|gelu\(",
    "silu_swish": r"SiLU|silu\(|[Ss]wish",
    "hardswish_mish": r"Hardswish|hardswish|Mish|mish\(",
    "maxpool": r"MaxPool2d|max_pool2d",
    "avgpool_strided": r"AvgPool2d\(\s*\d|avg_pool2d\(",
    "global_avgpool": r"AdaptiveAvgPool2d|adaptive_avg_pool2d|\.mean\(\s*\[?\s*-?[23]",
    "dropout": r"Dropout\(|dropout\(",
    "opt_sgd": r"optim\.SGD",
    "opt_adam_adamw": r"optim\.Adam",
    "lr_scheduler": r"lr_scheduler|OneCycleLR|CosineAnnealing",
    "label_smoothing": r"label_smoothing",
    "ladder_64_to_512": r"64[^\n]{0,40}128[^\n]{0,40}256[^\n]{0,40}512|\[\s*2\s*,\s*2\s*,\s*2\s*,\s*2\s*\]",
}
RX = {k: re.compile(v) for k, v in F.items()}


def feats(code):
    return {k: int(bool(r.search(code or ""))) for k, r in RX.items()}


rows = []  # dict(source, group, network, acc, params, code_feats..., orig_feats...)


def add(source, group, network, code, orig=None, acc=None, params=None, cls=None):
    r = {"source": source, "group": group, "network": network, "acc": acc, "params": params, "cls": cls}
    f = feats(code)
    r.update({f"f_{k}": v for k, v in f.items()})
    if orig is not None:
        o = feats(orig)
        r.update({f"o_{k}": v for k, v in o.items()})
    rows.append(r)


# 1. dataset
ds = [json.loads(x) for x in open(DS)]
top = [d for d in ds if d["group"] == "top"]
for i, d in enumerate(top):
    add("dataset", "DS top-50" if i < 50 else "DS top-51..300", d["nn"], d["code"], acc=d["acc"], params=d["params"])
for d in ds:
    if d["group"] == "random":
        add("dataset", "DS random-300", d["nn"], d["code"], acc=d["acc"], params=d["params"])
    elif d["group"] == "orig":
        add("dataset", "E13 originals (DS)", d["nn"], d["code"], acc=d["acc"], params=d["params"])

# 2. E13 generated (1-epoch screen accuracy, structure class, params)
orig13 = {p.parent.name: p.read_text() for p in (E13 / "candidates").glob("*/original.py")}
meta = {(r["arm"], r["B"]): r for r in csv.DictReader(open(E13 / "generated_models.csv"))}
acc13 = defaultdict(list)
for r in csv.DictReader(open(E13 / "screen_trainings.csv")):
    if r.get("accuracy_pct"):
        acc13[(r["arm"], str(r["B"]))].append(float(r["accuracy_pct"]))
short = lambda n: n.split("-")[0] if n.count("-") >= 4 else n  # noqa: E731
for g in (json.loads(x) for x in open(E13 / "generated_code.jsonl")):
    arm = "force" if g["arm"].startswith("force") else g["arm"]
    m = meta.get((g["arm"], str(g["B"])), {})
    a = acc13.get((g["arm"], str(g["B"])))
    add("E13", f"E13 {arm}", short(g["network"]), g["code"], orig=orig13.get(short(g["network"])),
        acc=st.mean(a) if a else None, params=float(m["structure_params"]) if m.get("structure_params") else None,
        cls=m.get("structure_cls"))

# 3. E9 / E10 (edit prompt) and E12 (architecture changes, web vs own)
for exp, pat, lab in (("E9", "E9_*/generation/discovery", "E9 edit (Qwen3.6)"),
                      ("E10", "E10_*/generation/discovery", "E10 edit (Qwen3.8)"),
                      ("E12", "E12_*/generation/own*", "E12 own"), ("E12", "E12_*/generation/web*", "E12 web")):
    for d in sorted(ARCH.glob(pat + "/synth_nn/B*")):
        f = d / "new_nn.py"
        o = next(d.glob("original_*.py"), None)
        if f.is_file():
            add(exp, lab, o.stem[9:] if o else "?", f.read_text(), orig=o.read_text() if o else None)

# outputs
keys = list(F)
with open(OUT / "blocks_per_model.csv", "w", newline="") as f:
    cols = ["source", "group", "network", "acc", "params", "cls"] + [f"f_{k}" for k in keys] + [f"o_{k}" for k in keys]
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)

order = ["DS top-50", "DS top-51..300", "DS random-300", "E13 originals (DS)", "E9 edit (Qwen3.6)", "E10 edit (Qwen3.8)",
         "E12 own", "E12 web", "E13 small", "E13 own", "E13 force", "E13 r18"]
groups = defaultdict(list)
for r in rows:
    groups[r["group"]].append(r)
order = [g for g in order if g in groups]
lines = []
P = lines.append
P("1. Prevalence of each feature (% of models in the group)")
abbr = {g: g.replace("DS ", "").replace(" (DS)", "").replace("(Qwen3.", "(Q3.") for g in order}
P(f"{'feature':20s}" + "".join(f"{abbr[g][:12]:>13s}" for g in order))
P(f"{'n':20s}" + "".join(f"{len(groups[g]):>13d}" for g in order))
for k in keys:
    P(f"{k:20s}" + "".join(f"{100 * st.mean(r['f_' + k] for r in groups[g]):>13.0f}" for g in order))
med = lambda xs: st.median(xs) if xs else float("nan")  # noqa: E731
P(f"{'median params (M)':20s}" + "".join(
    f"{med([r['params'] / 1e6 for r in groups[g] if r['params']]):>13.2f}" for g in order))
P(f"{'ResNet-18 size %':20s}" + "".join(
    f"{100 * st.mean(int(bool(r['params']) and abs(r['params'] - 11173962) < 2000) for r in groups[g]):>13.0f}"
    for g in order))
P(f"{'median acc ep1':20s}" + "".join(
    f"{med([r['acc'] for r in groups[g] if r['acc'] is not None]):>13.2f}" for g in order))
P("   (acc: dataset groups = their best epoch-1 record; E13 = mean of their 1-epoch screen trainings; E9-E12: none)")

P("\n2. LLM outputs: % of models that ADD a feature absent from their original / REMOVE one present in it")
llm = [g for g in order if g.startswith(("E9", "E10", "E12", "E13 s", "E13 o", "E13 f", "E13 r"))]
P(f"{'feature':20s}" + "".join(f"{abbr[g][:12]:>13s}" for g in llm))
for k in keys:
    cells = []
    for g in llm:
        rs = [r for r in groups[g] if f"o_{k}" in r]
        ad = 100 * st.mean(int(r[f"f_{k}"] and not r[f"o_{k}"]) for r in rs) if rs else float("nan")
        rm = 100 * st.mean(int(r[f"o_{k}"] and not r[f"f_{k}"]) for r in rs) if rs else float("nan")
        cells.append(f"{ad:>6.0f}/{rm:<6.0f}")
    P(f"{k:20s}" + "".join(f"{c:>13s}" for c in cells))

P("\n3. E13 screen (1 epoch, all arms): mean accuracy with / without the feature (descriptive, confounded)")
e13 = [r for r in rows if r["source"] == "E13" and r["acc"] is not None]
for k in keys:
    a = [r["acc"] for r in e13 if r["f_" + k]]
    b = [r["acc"] for r in e13 if not r["f_" + k]]
    if a and b:
        P(f"  {k:20s} with {st.mean(a):6.2f} (n {len(a):3d})   without {st.mean(b):6.2f} (n {len(b):3d})")
(OUT / "blocks_summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
