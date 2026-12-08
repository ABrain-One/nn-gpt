"""E15: settings for each generated model (no LLM, no training).

Usage: python3 e15_prm.py GEN_RUN_DIR ARM
For every GEN_RUN_DIR/synth_nn/B*/ with new_nn.py: arm s0 -> the record's settings R; arms s1-s3 -> the last <prm>
JSON block of the LLM's answer (full_output.txt) if valid (lr in (0, 1], batch in {16, 32, 64, 128}, momentum in
[0, 1), transform in {norm_32, norm_32_flip}), else R. Writes prm_override.json and prm_source.txt ("llm" or
"record: <why>") in each folder and prints a count.
"""
import json
import re
import sys
from pathlib import Path

R = {"lr": 0.002, "batch": 64, "momentum": 0.75, "transform": "norm_32_flip"}
RUN, ARM = Path(sys.argv[1]).expanduser(), sys.argv[2]
RX = re.compile(r"<prm>(.*?)</prm>", re.S | re.I)


def check(p):
    if not isinstance(p, dict):
        return "not a JSON object"
    try:
        lr, b, m, t = float(p["lr"]), int(p["batch"]), float(p["momentum"]), str(p["transform"])
    except (KeyError, TypeError, ValueError) as e:
        return f"missing or wrong key: {e}"
    if not 0 < lr <= 1:
        return f"lr {lr} outside (0, 1]"
    if b not in (16, 32, 64, 128):
        return f"batch {b} not in 16/32/64/128"
    if not 0 <= m < 1:
        return f"momentum {m} outside [0, 1)"
    if t not in ("norm_32", "norm_32_flip"):
        return f"transform {t} not allowed"
    return ""


n = {"llm": 0, "record": 0}
for d in sorted((RUN / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
    if not (d / "new_nn.py").is_file():
        continue
    prm, src = dict(R), "record: arm s0"
    if ARM != "s0":
        out = (d / "full_output.txt").read_text(errors="replace") if (d / "full_output.txt").is_file() else ""
        blocks = RX.findall(out)
        if not blocks:
            src = "record: no <prm> block"
        else:
            try:
                p = json.loads(blocks[-1].strip().strip("`").replace("json\n", "", 1))
                why = check(p)
            except json.JSONDecodeError as e:
                p, why = None, f"invalid JSON: {e}"
            if why:
                src = f"record: {why}"
            else:
                prm = {"lr": float(p["lr"]), "batch": int(p["batch"]), "momentum": float(p["momentum"]),
                       "transform": p["transform"]}
                src = "llm"
    (d / "prm_override.json").write_text(json.dumps(prm))
    (d / "prm_source.txt").write_text(src + "\n")
    n["llm" if src == "llm" else "record"] += 1
print(f"{RUN.name}: settings from the LLM {n['llm']}, record settings {n['record']}")
