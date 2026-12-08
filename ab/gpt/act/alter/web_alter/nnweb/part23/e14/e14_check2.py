"""E14 phase 0c (read-only, CPU): what the two bars are made of.

Usage (on .57, venv active, from ~/nn-gpt): nice -n 19 python ~/e13/e14_check2.py
1. Pretrained bar: the 97.17% model's code (backbone, weights, optimizer, scheduler lines) and, over all pretrained
   networks at epoch 1, the backbone names used (from get_model('...')) with count and best accuracy.
2. Training recipe inside model code: how many CIFAR-10 networks use an LR scheduler, label smoothing or other
   recipe features in their own train_setup/learn, and the best epoch-1 accuracy of those (from scratch / pretrained).
"""
import re

import ab.nn.api as api

PRE = re.compile(r"pretrained\s*=\s*True|weights\s*=\s*(?!None\b)[A-Za-z_\"']|get_model\(|load_state_dict_from_url|"
                 r"from_pretrained\(|IMAGENET1K|hub\.load\(")
BB = re.compile(r"get_model\(\s*['\"]?([A-Za-z0-9_]+)")
TOP = "rl-bb-init-9afa16ef0a594d169de27b3937e62168"

df = api.data(only_best_accuracy=True, task="img-classification", dataset="cifar-10", metric="acc")
df["acc"] = df.accuracy * 100
e1 = df[df.epoch == 1].sort_values("acc", ascending=False).drop_duplicates("nn")

r = e1[e1.nn == TOP].iloc[0]
print(f"== {TOP}: epoch 1 {r.acc:.2f}  prm {r.prm}")
code = str(r.nn_code)
keep = re.compile(r"get_model|weights|pretrained|resize|Resize|interpolate|Linear|def train_setup|def learn|optim|"
                  r"scheduler|criterion|label_smoothing|freeze|requires_grad|in_shape|amp|autocast")
lines = [ln.rstrip() for ln in code.splitlines() if keep.search(ln)]
print(f"   code: {len(code.splitlines())} lines; relevant lines:")
for ln in lines[:45]:
    print("   | " + ln[:150])
print()

pre = e1[e1.nn_code.astype(str).str.contains(PRE)]
bb = {}
for x in pre.itertuples():
    for name in set(BB.findall(str(x.nn_code))) or {"(other)"}:
        n, best = bb.get(name, (0, 0.0))
        bb[name] = (n + 1, max(best, x.acc))
print(f"== pretrained networks at epoch 1: {len(pre)}; backbone names in get_model(...):")
for name, (n, best) in sorted(bb.items(), key=lambda kv: -kv[1][1])[:20]:
    print(f"   {name:28s} {n:6d} nets  best {best:6.2f}")
print()

feat = {"lr_scheduler": r"lr_scheduler|OneCycleLR|CosineAnnealing|StepLR|LambdaLR",
        "label_smoothing": r"label_smoothing",
        "AdamW/Adam": r"optim\.AdamW|optim\.Adam\b|optim\.Adam\(",
        "grad clipping": r"clip_grad",
        "mixed precision": r"autocast|GradScaler"}
scr = e1[~e1.nn_code.astype(str).str.contains(PRE)]
print("== recipe features in the model code (epoch-1 records): from scratch / pretrained")
for name, pat in feat.items():
    a = scr[scr.nn_code.astype(str).str.contains(pat)]
    b = pre[pre.nn_code.astype(str).str.contains(pat)]
    fa = f"{len(a):6d} nets, best {a.acc.max():6.2f}" if len(a) else f"{0:6d} nets"
    fb = f"{len(b):6d} nets, best {b.acc.max():6.2f}" if len(b) else f"{0:6d} nets"
    print(f"   {name:16s} scratch {fa}   |  pretrained {fb}")
