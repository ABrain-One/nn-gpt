"""Build the E15 prompt material (no LLM, no training).

Usage: python3 e15_library.py DATASET_JSONL OUT_DIR [PARENTS_JSON]
Writes OUT_DIR/set_record.csv (the given model) and OUT_DIR/extra_library.json = {record nn: text} with the code, size
and 1-epoch accuracy of the 4 library models (fixed in the protocol); with PARENTS_JSON (S3: list of {code, acc,
params}), the parents are appended under "YOUR BEST DESIGNS SO FAR".
"""
import json
import sys
from pathlib import Path

DS, OUT = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
PAR = Path(sys.argv[3]).expanduser() if len(sys.argv) > 3 else None
RECORD = "GenFractalNet-be935b7beafbbdbd6338c39b635ef3f3"
LIB = [RECORD, "ga-mut-305", "unq-109d9dfee339a8ea9ce40485696cab1d", "DarkNet"]
ds = {d["nn"]: d for d in map(json.loads, open(DS))}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "set_record.csv").write_text("nn\n" + RECORD + "\n")
parts = ["STRONG MODELS from a dataset of trained CIFAR-10 networks (trained from scratch for exactly one epoch):\n"]
for i, n in enumerate(LIB, 1):
    d = ds[n]
    parts.append(f"### Model {i}: {d['acc']:.2f}% after 1 epoch, {d['params'] / 1e6:.2f}M parameters\n<nn>\n"
                 f"{d['code'].strip()}\n</nn>\n")
if PAR:
    parts.append("YOUR BEST DESIGNS SO FAR (same task, accuracy after 1 epoch from one training):\n")
    for i, p in enumerate(json.load(open(PAR)), 1):
        parts.append(f"### Design {i}: {p['acc']:.2f}% after 1 epoch, {p['params'] / 1e6:.2f}M parameters\n<nn>\n"
                     f"{p['code'].strip()}\n</nn>\n")
text = "\n".join(parts)
(OUT / ("extra_library.json" if not PAR else "extra_library_parents.json")).write_text(json.dumps({RECORD: text}))
print(f"library {len(LIB)} models{f' + {len(json.load(open(PAR)))} parents' if PAR else ''}: {len(text)} characters "
      f"(~{len(text) // 3} tokens) -> {OUT}")
