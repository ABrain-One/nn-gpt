"""P2: settings for each generated model (no LLM, no training). The training is fixed (protocol P2): every design gets
the record's settings, whatever the LLM wrote. Usage: python3 p2_prm.py GEN_RUN_DIR
Writes prm_override.json and prm_source.txt ("record: fixed (P2)") for every GEN_RUN_DIR/synth_nn/B*/ with new_nn.py."""
import json
import sys
from pathlib import Path

R = {"lr": 0.01, "batch": 32, "momentum": 0.9, "dropout": 0.2, "transform": "norm_256_flip"}
RUN = Path(sys.argv[1]).expanduser()
n = 0
for d in sorted((RUN / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
    if (d / "new_nn.py").is_file():
        (d / "prm_override.json").write_text(json.dumps(R))
        (d / "prm_source.txt").write_text("record: fixed (P2)\n")
        n += 1
print(f"{RUN.name}: record settings written for {n} designs")
