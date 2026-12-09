"""E13b cost estimate from the E13 verification logs (read-only), version 2.

Eval writes all results of a chunk at once, so file times do not measure training. Instead, each run's eval.log has,
per model, a line "[NNEval Assign] model_id=B<k> ..." and then one "Throughput: <x> samples/s" line per epoch.
Time per training epoch = 50,000 CIFAR-10 training images / throughput. The test pass (10,000 images, no backward) is
not in the throughput, so the estimate adds 20%: epoch = 1.2 x 50,000 / throughput (stated assumption).
Per network and arm: the median over its verify trainings. 50-epoch cost = 50 epochs x 3 trainings.
Usage: python3 e13b_timing.py ~/E13_qwen38_replace-and-verify_web-forced-vs-own_27nets
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

E = Path(sys.argv[1]).expanduser()
V = E / "verify57"
RUNS = {"force": "verify_force", "own": "verify_own", "r18": "verify_r18", "small": "verify_small",
        "original": "originals"}
OPTIONS = {"A": ["UNet2D", "MNASNet", "ICNet", "SwinTransformer", "DPN107", "DPN131"],
           "B": ["SwinTransformer", "FractalNet", "ConvNeXt", "AirNet"],
           "C": ["UNet2D", "MNASNet", "ICNet", "SwinTransformer", "FractalNet"]}
ARMS = ["force", "own", "r18", "original"]
TRAIN, EVAL_FACTOR, EPOCHS, REPS = 50000, 1.2, 50, 3
short = lambda n: n.split("-")[0] if n.count("-") >= 4 else n  # noqa: E731
ASSIGN = re.compile(r"\[NNEval Assign\] model_id=(B\d+)")
THR = re.compile(r"Throughput: ([0-9.]+) samples/s")

thr = {}
for arm, run in RUNS.items():
    net_of = {}
    for line in (V / run / "results.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            net_of[f"B{r['B']}"] = short(r["nn"])
    cur = None
    for line in (V / run / "eval.log").read_text(errors="replace").splitlines():
        m = ASSIGN.search(line)
        if m:
            cur = m.group(1)
            continue
        m = THR.search(line)
        if m and cur in net_of:
            thr.setdefault((net_of[cur], arm), []).append(float(m.group(1)))

def epoch_s(net, arm):
    t = thr.get((net, arm))
    return EVAL_FACTOR * TRAIN / st.median(t) if t else None

print(f"throughput lines found for {len(thr)} network-arm pairs; epoch = {EVAL_FACTOR} x {TRAIN} / throughput\n")
for opt, nets in OPTIONS.items():
    total, rows = 0.0, []
    for net in nets:
        for arm in ARMS:
            s = epoch_s(net, arm)
            if s is None:
                continue
            cost = s * EPOCHS * REPS / 3600
            total += cost
            rows.append(f"  {net:16s} {arm:9s} epoch {s / 60:5.1f} min   one 50-epoch training {s * EPOCHS / 3600:5.1f} h"
                        f"   x{REPS}: {cost:6.1f} h")
    print(f"Option {opt}: {', '.join(nets)}")
    print("\n".join(rows))
    print(f"  total about {total:.0f} GPU hours = {total / 24:.1f} days on one GPU\n")
longest = sorted(((epoch_s(n, a) * EPOCHS / 3600, n, a) for n, a in thr), reverse=True)[:5]
print("longest single 50-epoch trainings: " + "; ".join(f"{n} {a} {h:.1f} h" for h, n, a in longest))
