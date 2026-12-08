"""P7 ladder analysis (rules fixed in P7_protocol.md), stdlib only; runs on the Mac or a machine.
Usage: python3 p7_ladder.py L1=summary_L1.json L2=... L3=... L4=... dec=decision_A.json dec=decision_B.json [c=P7c_decision.json ...]
1. Per band: proposals, passed, screened, similarity, screen minus the record of the same round (mean, median, max,
   top-3 mean), designs below 90%.
2. Spearman correlation of similarity and (screen - record) over all screened P7 designs.
3. Expected maximum of (screen - record) among N designs drawn without replacement from a band (exact order statistic),
   N = 1, 3, 5, 10, 20, all: the effect of the NUMBER of designs per band.
4. Verified best per band against the record (decision files), P7c if present."""
import json
import math
import statistics as st
import sys

summ, decs, conf = {}, [], []
for a in sys.argv[1:]:
    k, v = a.split("=", 1)
    if k == "dec":
        decs.append(json.load(open(v)))
    elif k == "c":
        conf.append(json.load(open(v)))
    else:
        summ[k] = json.load(open(v))


def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for t in range(i, j + 1):
            r[o[t]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b); ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else float("nan")


def exp_max(vals, n):
    v = sorted(vals); m = len(v)
    if n > m:
        return float("nan")
    tot = math.comb(m, n)
    return sum(v[i] * math.comb(i, n - 1) for i in range(n - 1, m)) / tot


print("1. Screening per band (screen minus the record screened in the same round; one training each)")
print(f"{'band':5s} {'prop':>4s} {'pass':>4s} {'scr':>4s} {'sim':>6s} {'mean':>6s} {'median':>6s} {'max':>6s} {'top3':>6s} {'<90':>4s}")
allS, allD = [], []
for b in sorted(summ):
    rows = summ[b]
    sc = [x for x in rows if x["screen"] is not None and x["record_screen"] is not None]
    D = sorted([x["screen"] - x["record_screen"] for x in sc], reverse=True)
    S = [x["jacc_record"] for x in sc]
    allS += S; allD += [x["screen"] - x["record_screen"] for x in sc]
    if D:
        print(f"{b:5s} {len(rows):4d} {sum(x['passed'] for x in rows):4d} {len(sc):4d} {st.mean(S):6.3f} {st.mean(D):+6.2f} "
              f"{st.median(D):+6.2f} {max(D):+6.2f} {st.mean(D[:3]):+6.2f} {sum(x['screen'] < 90 for x in sc):4d}")
print(f"\n2. Spearman(similarity, screen - record), all {len(allS)} screened designs: {spearman(allS, allD):+.2f}")
print("\n3. Expected maximum of (screen - record) among N designs of a band")
Ns = [1, 3, 5, 10, 20]
print(f"{'band':5s} " + " ".join(f"N={n:<3d}" for n in Ns) + "  all")
for b in sorted(summ):
    D = [x["screen"] - x["record_screen"] for x in summ[b] if x["screen"] is not None and x["record_screen"] is not None]
    if D:
        print(f"{b:5s} " + " ".join(f"{exp_max(D, n):+5.2f}" if n <= len(D) else "  -  " for n in Ns) + f"  {max(D):+.2f} (n={len(D)})")
print("\n4. Verified best per band (10 trainings each, against the record of the same session, Welch 95%)")
for d in decs:
    rec = d["mean"].get("record")
    for b, x in sorted(d["bands"].items()):
        print(f"  {b}: mean {d['mean'][b]:.2f} vs record {rec:.2f}: D {x['D']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}] "
              f"-> {'ACCEPTED' if x['accepted'] else 'not accepted'}")
for d in conf:
    for b, x in sorted(d["bands"].items()):
        m = d["mean"][b]
        print(f"  P7c {b}: mean {m:.2f} vs record {d['mean']['record']:.2f}: D {x['D']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]; "
              f"beats the record, replicated: {'YES' if x['lo'] > 0 else 'NO'}; +1 point: {'YES' if x['D'] >= 1 else 'NO'}; "
              f"with confidence: {'YES' if x['lo'] >= 1 else 'NO'}; mean >= 98.17: {'YES' if m >= 98.17 else 'NO'}")
