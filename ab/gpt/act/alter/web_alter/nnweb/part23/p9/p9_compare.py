"""P9 comparison of the arms (rules fixed in P9_protocol.md), stdlib only. Usage: python3 p9_compare.py C=summary_C.json S=summary_S.json
PRIMARY (descriptive test): C - S in (screen - record of the same round), Welch 95% on the means, and bootstrap 95% on
the medians (20,000 resamples, seed 1). Secondary: C - S in similarity to the record; maximum per arm."""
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
bs = sorted(st.median(random.choices(D["C"], k=len(D["C"]))) - st.median(random.choices(D["S"], k=len(D["S"])))
            for _ in range(20000))
for k in ("C", "S"):
    print(f"{k}: n {len(D[k])}, sim {st.mean(J[k]):.3f}, mean {st.mean(D[k]):+.2f}, median {st.median(D[k]):+.2f}, max {max(D[k]):+.2f}")
d, lo, hi = welch(D["C"], D["S"])
print(f"PRIMARY C - S (screen - record): mean {d:+.2f} [{lo:+.2f}, {hi:+.2f}]; median {st.median(D['C']) - st.median(D['S']):+.2f} "
      f"[{bs[500]:+.2f}, {bs[19499]:+.2f}]")
d, lo, hi = welch(J["C"], J["S"])
print(f"C - S similarity to the record: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
