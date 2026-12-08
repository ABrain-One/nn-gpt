"""E17: fixed settings for every generated model (lr 0.002, batch 128, momentum 0.75, norm_32_flip).
Usage: python3 e17_fix_prm.py GEN_RUN_DIR   (writes prm_override.json and prm_source.txt in every folder with code)
"""
import json
import sys
from pathlib import Path

R = {"lr": 0.002, "batch": 128, "momentum": 0.75, "transform": "norm_32_flip"}
n = 0
for d in sorted((Path(sys.argv[1]).expanduser() / "synth_nn").glob("B*")):
    if (d / "new_nn.py").is_file():
        (d / "prm_override.json").write_text(json.dumps(R))
        (d / "prm_source.txt").write_text("fixed: E17\n")
        n += 1
print(f"{sys.argv[1]}: fixed settings for {n} models")
