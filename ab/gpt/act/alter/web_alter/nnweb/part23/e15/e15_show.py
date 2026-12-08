"""Show the selected E15 proposals (no training): batch, B, screen accuracy, size, settings, similarity to the dataset,
the LLM's reason; copies their code to OUT_DIR/<arm>_<rank>.py.
Usage (on .56, venv with numpy): python e15_show.py E15_DIR SIGS_NPZ OUT_DIR
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e15_mh as mh  # noqa: E402

E, SIGS, OUT = (Path(a).expanduser() for a in sys.argv[1:4])
OUT.mkdir(parents=True, exist_ok=True)
z = np.load(SIGS, allow_pickle=False)
sel = json.loads((E / "selection.json").read_text())["selected"]
for arm, ss in sel.items():
    for s in ss:
        scr = Path(s["folder"])
        src = None
        for line in (scr.parents[1] / "results.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["B"] == s["B"]:
                src = Path(r["source"])
        code = (scr / "new_nn.py").read_text()
        sm = [a for a in json.loads((src / "attempts.json").read_text()) if a.get("stage") == "smoke"]
        sims = mh.similarity(mh.signature(code), z["sigs"])
        i = int(sims.argmax())
        out = (src / "full_output.txt").read_text(errors="replace")
        rs = re.findall(r"<reason>(.*?)</reason>", out, re.S | re.I)
        name = f"{arm}_{s['rank']}"
        (OUT / f"{name}.py").write_text(code)
        print(f"== {name}: batch {s['batch']} B{s['B']}, screen {s['screen_acc']:.2f}, params {sm[-1].get('params')}, "
              f"rounds {len(sm)}, settings {(scr / 'prm_override.json').read_text().strip()} "
              f"({(scr / 'prm_source.txt').read_text().strip()}), max similarity {sims[i]:.2f} to {z['names'][i]}")
        print("   reason: " + " ".join((rs[-1] if rs else "").split())[:600])
print(f"code -> {OUT}")
