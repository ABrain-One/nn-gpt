"""Network-level re-analysis of a paired base/web experiment (the network is the independent unit).

Why: McNemar on pooled runs and Wilcoxon on pooled pairs treat the 5-10 samples of one network as independent;
with clustered pairs both are anti-conservative (Obuchowski, Stat. Med. 1998). Here every test uses one number
per network.
  success : per network, success rate web - base over its samples
            -> exact sign test over networks + sign-flip permutation test on the mean difference
  accuracy: per network, mean (web - base) over samples where both trained
            -> exact sign test (primary in E30) + sign-flip permutation test + network-cluster bootstrap 95% CI
Usage: python network_level.py BASE_RUN WEB_RUN   (run dirs with eval_results.csv from analyse_runs)
"""
import itertools
import math
import random
import sys

import pandas as pd


def sign_p(k, n):
    if n == 0:
        return float("nan")
    p = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * p)


def flip_p(d, n_mc=200000, seed=0):
    """two-sided sign-flip permutation p for the mean of d (exact up to 20 values, else Monte Carlo)"""
    d = [x for x in d if x == x]
    obs = abs(sum(d))
    if len(d) <= 20:
        hits = sum(abs(sum(s * x for s, x in zip(signs, d))) >= obs - 1e-12
                   for signs in itertools.product((1, -1), repeat=len(d)))
        return hits / 2 ** len(d)
    rng = random.Random(seed)
    hits = sum(abs(sum(x if rng.random() < .5 else -x for x in d)) >= obs - 1e-12 for _ in range(n_mc))
    return (hits + 1) / (n_mc + 1)


def boot_ci(d, n=20000, seed=0):
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return means[int(.025 * n)], means[int(.975 * n)]


def main(base_dir, web_dir):
    b = pd.read_csv(f"{base_dir}/eval_results.csv")
    w = pd.read_csv(f"{web_dir}/eval_results.csv")
    m = b.merge(w, on=["nn", "sample"], suffixes=("_b", "_w"))
    m = m[(m.status_b != "pending") & (m.status_w != "pending")]
    m["ok_b"], m["ok_w"] = m.status_b.eq("ok"), m.status_w.eq("ok")
    per = m.groupby("nn").agg(n=("ok_b", "size"), ok_b=("ok_b", "mean"), ok_w=("ok_w", "mean"))
    per["d_succ"] = per.ok_w - per.ok_b
    both = m[m.ok_b & m.ok_w].copy()
    both["d"] = both.acc_w - both.acc_b
    acc = both.groupby("nn")["d"].mean()
    ds = per.d_succ.tolist()
    up, dn = sum(x > 0 for x in ds), sum(x < 0 for x in ds)
    print(f"networks {len(per)} | pairs {len(m)}")
    print(f"SUCCESS  mean rate base {per.ok_b.mean():.3f} web {per.ok_w.mean():.3f} | per network web higher {up}, "
          f"lower {dn}, equal {len(ds) - up - dn} | sign p = {sign_p(min(up, dn), up + dn):.3f} | "
          f"sign-flip p = {flip_p(ds):.3f} | mean diff {sum(ds) / len(ds):+.3f}, 95% CI {boot_ci(ds)[0]:+.3f} .. {boot_ci(ds)[1]:+.3f}")
    da = acc.tolist()
    up, dn = sum(x > 0 for x in da), sum(x < 0 for x in da)
    if da:
        lo, hi = boot_ci(da)
        print(f"ACCURACY {len(da)} networks with >=1 pair both trained | web better {up}, worse {dn} | "
              f"sign p = {sign_p(min(up, dn), up + dn):.3f} | sign-flip p = {flip_p(da):.3f} | "
              f"mean of network means {sum(da) / len(da) * 100:+.2f} points, 95% CI {lo * 100:+.2f} .. {hi * 100:+.2f}")
        sd = pd.Series(da).std() * 100
        print(f"         SD of network means {sd:.2f} points (input for the Exp 4 power calculation)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
