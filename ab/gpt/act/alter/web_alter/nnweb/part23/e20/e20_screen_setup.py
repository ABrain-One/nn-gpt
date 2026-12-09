"""E20: build one screening session for a round (no training). = e15_screen_setup.py (7455acf7) with the two arms
named k0 and k1 instead of s0..s3.

Usage: python3 e20_screen_setup.py OUT_DIR BASE_DIR GEN_DIR_k0 GEN_DIR_k1
OUT_DIR gets the run "record" (one copy of BASE_DIR: the generation's base) and one run per arm with every generated
model that PASSED ITS CHECKS (last smoke test of the generation ok = true), B numbers kept, plus run_order.txt
(record k0 k1) for retrain_exp_e14.py (interleaved). Models with code that did not pass are listed in
OUT_DIR/excluded.txt with the last error.
"""
import json
import shutil
import sys
from pathlib import Path

OUT, REC = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
GENS = dict(zip(("k0", "k1"), (Path(a).expanduser() for a in sys.argv[3:5])))
if len(GENS) != 2:
    sys.exit("need two generation folders (k0, k1)")
if OUT.exists():
    sys.exit(f"{OUT} exists")
KEEP = ("new_nn.py", "dataframe.df", "prm_override.json", "prm_source.txt")


def last_smoke(d):
    try:
        att = json.loads((d / "attempts.json").read_text())
    except (OSError, ValueError):
        return None
    sm = [a for a in att if a.get("stage") == "smoke"]
    return sm[-1] if sm else None


def copy(src, dst):
    dst.mkdir(parents=True)
    for f in KEEP:
        if (src / f).is_file():
            shutil.copy2(src / f, dst / f)


rows, excluded = {}, []
copy(REC, OUT / "record" / "synth_nn" / "B0")
rows["record"] = [{"nn": "record", "B": 0, "code": True}]
for arm, g in GENS.items():
    rows[arm] = []
    for d in sorted((g / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
        if not ((d / "new_nn.py").is_file() and (d / "prm_override.json").is_file()):
            continue
        s = last_smoke(d)
        if not (s and s.get("ok") is True):
            excluded.append(f"{arm} {d.name}: {(s or {}).get('error', 'no smoke record')}"[:300])
            continue
        copy(d, OUT / arm / "synth_nn" / d.name)
        rows[arm].append({"nn": arm, "B": int(d.name[1:]), "code": True, "source": str(d)})
    (OUT / arm / "synth_nn").mkdir(parents=True, exist_ok=True)
for run, rs in rows.items():
    (OUT / run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    (OUT / run / "run_meta.json").write_text(json.dumps({"jobs": len(rs), "run": run}, indent=1))
(OUT / "run_order.txt").write_text("record\nk0\nk1\n")
(OUT / "excluded.txt").write_text("".join(x + "\n" for x in excluded))
print(f"{OUT}: " + ", ".join(f"{k} {len(v)}" for k, v in rows.items()) + f"; excluded (did not pass) {len(excluded)}")
