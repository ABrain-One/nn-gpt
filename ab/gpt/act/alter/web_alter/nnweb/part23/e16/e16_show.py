"""Show the E16 candidates (no training): round, B, screen accuracy, code md5, whether e16_1 and e16_2 are the same
code, the LLM's last <reason>; copies the code to OUT_DIR/<name>.py.
Usage (on .56): python3 e16_show.py E16_DIR OUT_DIR
"""
import difflib
import hashlib
import json
import re
import sys
from pathlib import Path

E, OUT = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
OUT.mkdir(parents=True, exist_ok=True)
sel = json.loads((E / "selection.json").read_text())["selected"]
codes = {}
for name, s in sel.items():
    if not s:
        continue
    scr = Path(s["folder"])
    code = (scr / "new_nn.py").read_text()
    codes[name] = code
    (OUT / f"{name}.py").write_text(code)
    src = None
    for line in (scr.parents[1] / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["B"] == int(scr.name[1:]) and r.get("source"):
            src = Path(r["source"])
    out = (src / "full_output.txt").read_text(errors="replace") if src and (src / "full_output.txt").is_file() else ""
    rs = re.findall(r"<reason>(.*?)</reason>", out, re.S | re.I)
    where = f"round {s.get('round')}" if "round" in s else f"E15 batch {s.get('batch')}"
    print(f"== {name}: {where} B{s['B']}, screen {s['screen_acc']:.2f}, code md5 "
          f"{hashlib.md5(code.encode()).hexdigest()[:8]}, {len(code.splitlines())} lines")
    print("   reason: " + " ".join((rs[-1] if rs else "").split())[:700])
if "e16_1" in codes and "e16_2" in codes:
    a, b = codes["e16_1"].splitlines(), codes["e16_2"].splitlines()
    ratio = difflib.SequenceMatcher(None, a, b).ratio()
    diff = [l for l in difflib.unified_diff(a, b, lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    print(f"\ne16_1 vs e16_2: identical={a == b}, line similarity {ratio:.3f}, {len(diff)} changed lines")
    for l in diff[:20]:
        print("   " + l[:150])
print(f"code -> {OUT}")
