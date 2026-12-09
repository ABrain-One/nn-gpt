"""P13 comparison of the arms (rules fixed in P13_protocol.md) = p9_compare.py with W (weakness in the prompt) and N
(without). Usage: python3 p13_compare.py W=summary_W.json N=summary_N.json
PRIMARY: W - N in (screen - record of the same round), Welch 95% on the means, and bootstrap 95% on
the medians (20,000 resamples, seed 1). Secondary: W - N in similarity to the record; maximum per arm."""
import json
import math
import random
import statistics as st
import sys

A = dict(a.split("=", 1) for a in sys.argv[1:])
R = {k: [x for x in json.load(open(v)) if x["screen"] is not None and x["record_screen"] is not None] for k, v in A.items()}
D = {k: [x["screen"] - x["record_screen"] for x in r] for k, r in R.items()}
J = {k: [x["jacc_record"] for x in r] for k, r in R.items()}


def welch(a, b):
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    return st.mean(a) - st.mean(b), st.mean(a) - st.mean(b) - 1.96 * se, st.mean(a) - st.mean(b) + 1.96 * se


random.seed(1)
bs = sorted(st.median(random.choices(D["W"], k=len(D["W"]))) - st.median(random.choices(D["N"], k=len(D["N"])))
            for _ in range(20000))
for k in ("W", "N"):
    print(f"{k}: n {len(D[k])}, sim {st.mean(J[k]):.3f}, mean {st.mean(D[k]):+.2f}, median {st.median(D[k]):+.2f}, max {max(D[k]):+.2f}")
d, lo, hi = welch(D["W"], D["N"])
print(f"PRIMARY W - N (screen - record): mean {d:+.2f} [{lo:+.2f}, {hi:+.2f}]; median {st.median(D['W']) - st.median(D['N']):+.2f} "
      f"[{bs[500]:+.2f}, {bs[19499]:+.2f}]")
d, lo, hi = welch(J["W"], J["N"])
print(f"W - N similarity to the record: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
BBS = {k: [x.get("backbones", []) for x in r] for k, r in R.items()}
for k in ("W", "N"):
    n = len(BBS[k]) or 1
    other = sum(1 for b in BBS[k] if b and not set(b) <= {"efficientnet_b3", "efficientnet_b1"})
    single = sum(1 for b in BBS[k] if len(b) == 1)
    print(f"{k}: backbones other than B3/B1 in {other} of {len(BBS[k])} screened designs ({100 * other / n:.0f}%); "
          f"one backbone only in {single} ({100 * single / n:.0f}%)")
