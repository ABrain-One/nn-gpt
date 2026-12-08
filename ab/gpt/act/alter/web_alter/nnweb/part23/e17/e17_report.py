"""E17 report (analysis fixed in E17_protocol.md; identical to e16_report.py db1c17d0). Run after verification.

Usage (on .56, venv with numpy): python e17_report.py E17_DIR SIGS_NPZ   (run "record" = the bar C)
1. Rounds: per round jobs, code, passed, trained; best and median screen accuracy (screen accuracies of finished
   rounds; descriptive: does the loop improve?).
2. Verification (10 trainings each): n, mean, sd; per candidate D = mean - mean(record), Welch 95% (t table);
   primary: the candidate with the highest verified mean beats the record if its CI > 0 (best-of-3, optimistic;
   also reported: every candidate). Verified single trainings above 74.66.
3. Candidates: parameters, settings, maximum MinHash similarity to the dataset.
"""
import ast
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np

E, SIGS = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "e15"))
import e15_mh as mh  # noqa: E402

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}


def prm_of(f):
    p = json.loads(f.read_text())["eval_args"]["prm"]
    return p if isinstance(p, dict) else ast.literal_eval(p)


def welch(a, b):
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1
    d = st.mean(a) - st.mean(b)
    t = T95[max(1, min(20, int(df)))]
    return d, d - t * se, d + t * se


print("1. Rounds (architecture only, training fixed)")
for r in (1, 2, 3, 4):
    g, s = E / "gen" / f"r{r}_s3", E / "screen" / f"r{r}" / "s3" / "synth_nn"
    jobs = sum(1 for x in (g / "results.jsonl").read_text().splitlines() if x.strip()) if (g / "results.jsonl").is_file() else 0
    code = sum((d / "new_nn.py").is_file() for d in (g / "synth_nn").glob("B*"))
    passed = sum(1 for d in s.glob("B*"))
    accs = [prm_of(d / "eval_info.json")["accuracy"] * 100 for d in s.glob("B*") if (d / "eval_info.json").is_file()]
    print(f"  r{r}: jobs {jobs}, code {code}, passed {passed}, trained {len(accs)}"
          + (f", screen best {max(accs):.2f}, median {st.median(accs):.2f}" if accs else ""))

print("\n2. Verification (1 epoch, 10 trainings each, interleaved, one session)")
V = E / "verify"
acc = {}
for run in (V / "run_order.txt").read_text().split():
    vals = []
    for d in sorted((V / run / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
        f = d / "eval_info.json"
        if f.is_file():
            p, over = prm_of(f), json.loads((d / "prm_override.json").read_text())
            if all(p.get(k) == v for k, v in over.items()):
                vals.append(p["accuracy"] * 100)
            else:
                print(f"  flag: {run}/{d.name} ran with other settings -> excluded")
    acc[run] = vals
    print(f"  {run:9s} n {len(vals):2d}  mean {st.mean(vals):6.2f}  sd {st.stdev(vals):5.2f}  "
          + " ".join(f"{x:.2f}" for x in vals))
cands = [r for r in acc if r != "record" and len(acc[r]) > 1]
print(f"\n  {'candidate':9s} {'D = mean - record (95% CI)':>32s}")
for r in cands:
    d, lo, hi = welch(acc[r], acc["record"])
    print(f"  {r:9s} {d:+10.2f} [{lo:+6.2f}, {hi:+6.2f}]")
best = max(cands, key=lambda r: st.mean(acc[r]))
d, lo, hi = welch(acc[best], acc["record"])
print(f"\n  PRIMARY: best verified {best} {st.mean(acc[best]):.2f}: D {d:+.2f} [{lo:+.2f}, {hi:+.2f}] -> "
      f"{'BEATS the record' if lo > 0 else 'does not beat the record'}")
above = [(r, x) for r in cands for x in acc[r] if x > 74.66]
print(f"  verified single trainings above 74.66: {len(above)} " + " ".join(f"{r}:{x:.2f}" for r, x in above))

print("\n3. Candidates")
z = np.load(SIGS, allow_pickle=False)
for r in cands:
    d = V / r / "synth_nn" / "B0"
    code = (d / "new_nn.py").read_text()
    sims = mh.similarity(mh.signature(code), z["sigs"])
    i = int(sims.argmax())
    src = Path(json.loads((V / r / "run_meta.json").read_text())["source"])
    params = None
    for line in (src.parents[1] / "results.jsonl").read_text().splitlines():
        x = json.loads(line)
        if x["B"] == int(src.name[1:]) and x.get("source"):
            sm = [a for a in json.loads((Path(x["source"]) / "attempts.json").read_text()) if a.get("stage") == "smoke"]
            params = sm[-1].get("params") if sm else None
    print(f"  {r:9s} params {params}, settings {(d / 'prm_override.json').read_text().strip()}, "
          f"max similarity {sims[i]:.2f} to {z['names'][i]}")
