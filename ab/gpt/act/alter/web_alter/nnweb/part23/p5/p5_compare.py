"""P5 comparison of the arms (protocol P5_protocol.md), stdlib only (runs on the Mac).
Usage: python3 p5_compare.py forced=summary_forced.json plain=summary_plain.json [p2=summary_p2.json]
Primary (fixed): (1) essential change: forced - plain in similarity to the record (Welch 95%); (2) Dr. Ignatov's
expectation, descriptive: forced has a lower AVERAGE but a higher MAXIMUM screen accuracy (minus the record of the same
round) than plain. Screens are single trainings; only verification decides acceptance."""
import json
import math
import statistics as st
import sys

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}


def welch(a, b):
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1
    d = st.mean(a) - st.mean(b)
    t = T95[max(1, min(20, int(df)))] if df < 21 else 1.96
    return d, d - t * se, d + t * se


arms = dict(a.split("=", 1) for a in sys.argv[1:])
S = {k: [x for x in json.load(open(v)) if x["screen"] is not None] for k, v in arms.items()}
A = {k: json.load(open(v)) for k, v in arms.items()}
print(f"{'arm':8s} {'prop':>4s} {'decl':>4s} {'scr':>4s} {'sim mean':>8s} {'sim<.60':>7s} {'scr mean':>8s} "
      f"{'scr max':>7s} {'d mean':>7s} {'d max':>6s} {'>rec':>5s}")
for k, s in S.items():
    J = [x["jacc_record"] for x in s]
    D = [x["screen"] - x["record_screen"] for x in s if x["record_screen"] is not None]
    print(f"{k:8s} {len(A[k]):4d} {sum(x['declined'] for x in A[k]):4d} {len(s):4d} {st.mean(J):8.3f} "
          f"{sum(j < 0.60 for j in J):7d} {st.mean(x['screen'] for x in s):8.2f} {max(x['screen'] for x in s):7.2f} "
          f"{st.mean(D):+7.2f} {max(D):+6.2f} {sum(d > 0 for d in D):5d}")
if "forced" in S and "plain" in S and len(S["forced"]) > 1 and len(S["plain"]) > 1:
    f, p = S["forced"], S["plain"]
    d, lo, hi = welch([x["jacc_record"] for x in f], [x["jacc_record"] for x in p])
    print(f"\n(1) similarity to the record, forced - plain: {d:+.3f} [{lo:+.3f}, {hi:+.3f}] -> "
          f"{'forcing gives essentially larger changes' if hi < 0 else 'not shown'}")
    df_ = [x["screen"] - x["record_screen"] for x in f]
    dp_ = [x["screen"] - x["record_screen"] for x in p]
    d, lo, hi = welch(df_, dp_)
    print(f"(2) screen minus record, forced - plain: mean {d:+.2f} [{lo:+.2f}, {hi:+.2f}]; max forced {max(df_):+.2f} "
          f"vs plain {max(dp_):+.2f} -> lower average: {'yes' if d < 0 else 'no'}, higher maximum: "
          f"{'yes' if max(df_) > max(dp_) else 'no'}")
