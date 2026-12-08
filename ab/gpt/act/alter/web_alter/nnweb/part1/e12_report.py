"""E12 report (rules pre-registered 5 Nov, before any E12 retrieval). Over ALL networks of set_e12.csv (27):
G_arm(n) = mean(verify arm) - mean(verify originals) for networks where the arm has a candidate, else 0.
Bootstrap 95% CI over networks (20,000 resamples, seed 0, networks sorted by name).
  Rule 1 (web find-and-verify improves the networks): mean of G_web has a CI lower bound > 0.
  Rule 2 (web beats the LLM's own knowledge): mean of G_web(n) - G_own(n) has a CI lower bound > 0.
  Rule 3 (not by size): Rule 1 with G_web(n) = 0 where the web candidate has more than 1.5 times the parameters of
          its original or its parameters cannot be counted; CI lower bound > 0.
Not rules: G_own (the same loop with the LLM's own changes); best-of-5; candidates only; winner's curse; the kind and
wording of every chosen change; parameters of every candidate.
Usage (venv active): python e12_report.py SET_CSV CANDIDATES_JSON CHANGES_CSV VERIFY_DIR [VERIFY_DIR ...]"""
import json
import random
import statistics as st
import sys
from pathlib import Path

import pandas as pd

set_csv, cj, chg = (Path(x).expanduser() for x in sys.argv[1:4])
verifies = [Path(x).expanduser() for x in sys.argv[4:]]
CH = pd.read_csv(chg).set_index(["run", "nn"]) if chg.exists() and chg.stat().st_size > 1 else None
NETS = sorted(pd.read_csv(set_csv)["nn"])
C = json.loads(cj.read_text())


def read(name):
    out = {}
    for v in verifies:
        run = v / name
        if not (run / "results.jsonl").exists():
            continue
        for line in (run / "results.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            d = run / "synth_nn" / f"B{r['B']}"
            acc = None
            if r.get("code") and (d / "eval_info.json").exists():
                acc = json.loads((d / "eval_info.json").read_text())["eval_results"]["accuracy"] * 100
            out.setdefault(r["nn"], []).append((acc, d))
    return out


def ok(xs):
    return [a for a, _ in xs or [] if a is not None]


def boot(d, n=20000, seed=0):
    rng, d = random.Random(seed), list(d)
    m = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return m[int(.025 * n)], m[int(.975 * n)]


def line(label, vals):
    lo, hi = boot(vals)
    return (f"{label}: {len(vals)} networks, mean {st.mean(vals):+.2f}, median {st.median(vals):+.2f}, positive "
            f"{sum(v > 0 for v in vals)}, zero {sum(v == 0 for v in vals)}, negative {sum(v < 0 for v in vals)}, "
            f"bootstrap 95% CI {lo:+.2f} .. {hi:+.2f}")


def params(path, df):
    try:
        import importlib.util
        import torch
        spec = importlib.util.spec_from_file_location(f"p{abs(hash(str(path)))}", path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        prm = dict(pd.read_pickle(df).get("prm") or {})
        for k, v in (("lr", 0.01), ("momentum", 0.9), ("dropout", 0.0)):
            prm.setdefault(k, v)
        net = m.Net((1, 3, 32, 32), (10,), prm, torch.device("cpu"))
        return sum(p.numel() for p in net.parameters())
    except Exception:  # noqa: BLE001
        return None


V = {arm: read(f"verify_{arm}") for arm in ("web", "own")}
VO = read("originals")  # retrain_exp.py puts the --originals run at OUT/originals
short = lambda n: n.split("-")[0] if n.count("-") >= 4 else n
G, B, size, curse, rows = {"web": {}, "own": {}}, {"web": {}, "own": {}}, {}, {"web": [], "own": []}, []
for n in NETS:
    o = ok(VO.get(n))
    for arm in ("web", "own"):
        c = C.get(n, {}).get(arm, {})
        x = ok(V[arm].get(n))
        if not c.get("candidate") or not x or not o:
            G[arm][n] = B[arm][n] = 0.0
            if arm == "web":
                size[n] = None
            continue
        G[arm][n], B[arm][n] = st.mean(x) - st.mean(o), max(x) - max(o)
        curse[arm].append((c["accuracy"] - C[n]["originals_mean"], G[arm][n]))
        if arm == "web":
            d = V[arm][n][0][1]
            po = params(next(iter(sorted(d.glob("original_*.py")))), d / "dataframe.df")
            pc = params(d / "new_nn.py", d / "dataframe.df")
            size[n] = (po, pc)
    rows.append(n)

print(f"E12 report: {len(NETS)} networks; verify folders {', '.join(map(str, verifies))}")
for arm in ("web", "own"):
    print(f"  {arm}: candidates for {sum(bool(C.get(n, {}).get(arm, {}).get('candidate')) for n in NETS)} networks")
print(f"\n{'network':16s} {'web cand':12s} {'G_web':>7s} {'own cand':12s} {'G_own':>7s} {'web-own':>8s} params web/orig")
for n in NETS:
    w, ow = C.get(n, {}).get("web", {}), C.get(n, {}).get("own", {})
    s = size.get(n)
    ratio = f"x{s[1] / s[0]:.2f}" if s and s[0] and s[1] else ("-" if not s else "not counted")
    print(f"{short(n)[:16]:16s} {(w.get('candidate') or '-')[:12]:12s} {G['web'][n]:+7.2f} "
          f"{(ow.get('candidate') or '-')[:12]:12s} {G['own'][n]:+7.2f} {G['web'][n] - G['own'][n]:+8.2f} {ratio}")

gw = [G["web"][n] for n in NETS]
diff = [G["web"][n] - G["own"][n] for n in NETS]
g3 = [0.0 if (size.get(n) is not None and (not size[n][0] or not size[n][1] or size[n][1] > 1.5 * size[n][0]))
      else G["web"][n] for n in NETS]
print()
for label, vals in (("Rule 1, G_web, all networks", gw), ("Rule 2, G_web - G_own, all networks", diff),
                    ("Rule 3, G_web without candidates above 1.5x parameters", g3)):
    print(line(label, vals))
    lo, _ = boot(vals)
    print(f"   -> {label.split(',')[0]}: {'PASSES' if lo > 0 else 'FAILS'} (CI lower bound {lo:+.2f})")
print("\n(not a rule) " + line("G_own, all networks", [G["own"][n] for n in NETS]))
print("(not a rule) " + line("best-of-5, web - originals", [B["web"][n] for n in NETS]))
print("(not a rule) " + line("best-of-5, own - originals", [B["own"][n] for n in NETS]))
print("\n(not a rule) chosen changes (run, kind, class, wording; web: source):")
for n in NETS:
    for arm in ("web", "own"):
        c = C.get(n, {}).get(arm, {}).get("candidate")
        if c and CH is not None and (c.split()[0], n) in CH.index:
            r = CH.loc[(c.split()[0], n)]
            print(f"  {short(n)[:16]:16s} {arm} {c.split()[0]:5s} G {G[arm][n]:+6.2f}  {r['kind']:7s} {str(r['cls'])[:20]:20s} "
                  f"{r['change'][:90]}" + (f"  [{r['url']}]" if arm == "web" and isinstance(r['url'], str) else ""))
for arm in ("web", "own"):
    cn = [n for n in NETS if C.get(n, {}).get(arm, {}).get("candidate") and G[arm][n] != 0]
    if cn:
        print(f"(not a rule) " + line(f"G_{arm}, candidate networks only", [G[arm][n] for n in cn]))
    if curse[arm]:
        adv, ver = zip(*curse[arm])
        print(f"(not a rule) winner's curse {arm}: find advantage {st.mean(adv):+.2f}, verify {st.mean(ver):+.2f}")
