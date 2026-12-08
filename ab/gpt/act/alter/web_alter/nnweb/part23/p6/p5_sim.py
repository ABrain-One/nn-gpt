"""Code similarity as the NN Dataset defines it (ab/nn/util/NNAnalysisSimilarity.py): tokens TOKEN_RE, 7-token
shingles; here the EXACT Jaccard of the two shingle sets (the quantity the dataset's 128-permutation MinHash
estimates). Bands as ab/nn/util/db/Query.py SIM_BANDS. Usage: python p5_sim.py A.py B.py [...] (pairs to the first)."""
import re
import sys

TOKEN_RE = re.compile(r"[A-Za-z_]\w*|[^\s]")
BANDS = [("very_low_far", 0.0, 0.30), ("very_low_near", 0.30, 0.60), ("low", 0.60, 0.85), ("medium", 0.85, 0.95),
         ("high", 0.95, 0.98), ("very_high", 0.98, 1.0000001)]


def shingles(code, n=7):
    t = TOKEN_RE.findall(code or "")
    if len(t) < n:
        return {" ".join(t)} if t else set()
    return {" ".join(t[i:i + n]) for i in range(len(t) - n + 1)}


def jaccard(a, b):
    sa, sb = (a if isinstance(a, set) else shingles(a)), (b if isinstance(b, set) else shingles(b))
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


def band(j):
    return next(n for n, lo, hi in BANDS if lo <= j < hi)


if __name__ == "__main__":
    base = open(sys.argv[1]).read()
    for f in sys.argv[2:]:
        j = jaccard(base, open(f).read())
        print(f"{j:.3f} {band(j):14s} {f}")
