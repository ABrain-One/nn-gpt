"""P1 prompt material (no LLM, no training; reads the installed NN Dataset).

Usage (on .57, venv): python p1_library.py OUT_DIR [PARENTS_JSON]
Writes OUT_DIR/set_p1.csv (the record row) and OUT_DIR/extra_library.json (or extra_library_parents.json with
PARENTS_JSON) = {record nn: text}: the 4 library models (fixed in the protocol: the strongest epoch-1 CIFAR-10 models
after the record from distinct families or backbone pairs, all within the size limit; sizes counted by p1_info.py on
19 Nov) with code, size, 1-epoch accuracy and settings; with PARENTS_JSON (list of {code, acc, params}) the parents
are appended under "YOUR BEST DESIGNS SO FAR".
"""
import json
import sys
from pathlib import Path

import ab.nn.api as api

OUT = Path(sys.argv[1]).expanduser()
PAR = Path(sys.argv[2]).expanduser() if len(sys.argv) > 2 else None
RECORD = "rl-bb-init-9afa16ef0a594d169de27b3937e62168"
LIB = [("rl-bb-init-5e0d976f06a52ed1d7185c861be937de", 16_007_642),
       ("rl-back-init-024c197644a262ea072f209e9ce83f03", 15_798_234),
       ("l2-6bf9556e049886c92cf4b8feab1a5e8d", 13_838_898),
       ("l2-k3-77c23f4c4865c1d459d70462594c2af8", 21_575_130)]
df = api.data(task="img-classification", dataset="cifar-10", metric="acc")
df = df[df.epoch == 1]
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "set_p1.csv").write_text("nn\n" + RECORD + "\n")
parts = ["STRONG MODELS from a dataset of trained CIFAR-10 networks (ImageNet-pretrained torchvision backbones, "
         "fine-tuned for exactly one epoch):\n"]
for i, (n, params) in enumerate(LIB, 1):
    r = df[df.nn == n].sort_values("accuracy", ascending=False).iloc[0]
    prm = {k: v for k, v in r.prm.items() if k in ("lr", "batch", "momentum", "dropout", "transform")}
    parts.append(f"### Model {i}: {r.accuracy * 100:.2f}% after 1 epoch, {params / 1e6:.2f}M parameters, settings "
                 f"{json.dumps(prm)}\n<nn>\n{str(r.nn_code).strip()}\n</nn>\n")
if PAR:
    parts.append("YOUR BEST DESIGNS SO FAR (same task, accuracy after 1 epoch from one training):\n")
    for i, p in enumerate(json.load(open(PAR)), 1):
        pa = f"{p['params'] / 1e6:.2f}M parameters" if p.get("params") else "size unknown"
        parts.append(f"### Design {i}: {p['acc']:.2f}% after 1 epoch, {pa}\n<nn>\n{p['code'].strip()}\n</nn>\n")
text = "\n".join(parts)
(OUT / ("extra_library.json" if not PAR else "extra_library_parents.json")).write_text(json.dumps({RECORD: text}))
print(f"library {len(LIB)} models{f' + {len(json.load(open(PAR)))} parents' if PAR else ''}: {len(text)} characters "
      f"(~{len(text) // 3} tokens) -> {OUT}")
