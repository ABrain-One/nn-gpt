"""Check every number of the 27 Oct documents against the raw result files on this machine (read-only).

Prints one line per claim: OK / DIFF / SKIP, the value in the documents, the value measured here.
Runs the .56 checks where the .56 folders exist and the .57 checks where the .57 folders exist.
Usage (venv active): python ~/thesis_evidence/verify_docs.py | tee ~/verify_$(hostname).txt
"""
import hashlib
import itertools
import json
import math
import random
import re
import statistics as st
from pathlib import Path

H = Path.home()
N_OK = N_DIFF = N_SKIP = 0


def out(status, name, doc, got):
    global N_OK, N_DIFF, N_SKIP
    N_OK += status == "OK"
    N_DIFF += status == "DIFF"
    N_SKIP += status == "SKIP"
    print(f"{status:4s} | {name} | doc: {doc} | here: {got}", flush=True)


def chk(name, doc, got, tol=None):
    if got is None:
        return out("SKIP", name, doc, "missing")
    if tol is None:
        ok = str(got) == str(doc)
    else:
        try:
            ok = abs(float(got) - float(doc)) <= tol
        except (TypeError, ValueError):
            ok = False
    out("OK" if ok else "DIFF", name, doc, got)


def section(title):
    print(f"\n===== {title} =====", flush=True)


def guard(fn):
    try:
        fn()
    except Exception as e:  # never stop the whole check
        out("SKIP", fn.__name__, "-", f"{type(e).__name__}: {e}"[:200])


def md5(p):
    p = Path(p).expanduser()
    return hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else None


def acc_of(d):
    f = d / "eval_info.json"
    return json.loads(f.read_text())["eval_results"]["accuracy"] * 100 if f.exists() else None


def load(run):
    rows = []
    for line in (run / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        d = run / "synth_nn" / f"B{r['B']}"
        s1 = run / "stage1" / f"B{r['B']}.json"
        plan = (json.loads(s1.read_text()).get("plan") if s1.exists() else None) or {}
        err = (d / "error.txt").read_text(errors="replace").strip().splitlines()[-1] if (d / "error.txt").exists() else ""
        rows.append(dict(B=r["B"], nn=r["nn"].split("-")[0], sample=int(r.get("sample") or 0), code=bool(r.get("code")),
                         acc=acc_of(d) if r.get("code") else None, used=bool(r.get("used_suggestion")), err=err,
                         plan=str(plan.get("change") or ""), s1=s1))
    return rows


def sign_p(k, n):
    return float("nan") if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n)


def flip_p(d, seed=0):
    d, obs = list(d), abs(sum(d))
    if len(d) <= 20:
        return sum(abs(sum(s * x for s, x in zip(sg, d))) >= obs - 1e-12
                   for sg in itertools.product((1, -1), repeat=len(d))) / 2 ** len(d)
    rng, n = random.Random(seed), 200000
    return (sum(abs(sum(x if rng.random() < .5 else -x for x in d)) >= obs - 1e-12 for _ in range(n)) + 1) / (n + 1)


def boot(d, n=20000, seed=0):
    rng, d = random.Random(seed), list(d)
    m = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return m[int(.025 * n)], m[int(.975 * n)]


def mean_by_nn(rows):
    g = {}
    for r in rows:
        if r["acc"] is not None:
            g.setdefault(r["nn"], []).append(r["acc"])
    return {k: st.mean(v) for k, v in g.items()}


def pair_diffs(base, web):
    b = {(r["nn"], r["sample"]): r for r in base}
    out_ = {}
    for w in web:
        x = b.get((w["nn"], w["sample"]))
        if x and x["acc"] is not None and w["acc"] is not None:
            out_.setdefault(w["nn"], []).append((w["sample"], w["acc"] - x["acc"]))
    return out_


def netstats(prefix, d, doc):
    d = [round(x, 6) for x in d]
    up, dn = sum(x > 0 for x in d), sum(x < 0 for x in d)
    lo, hi = boot(d)
    chk(f"{prefix}: networks", doc["n"], len(d))
    chk(f"{prefix}: higher / lower", doc["ud"], f"{up}/{dn}")
    chk(f"{prefix}: mean", doc["mean"], round(st.mean(d), 2), 0.005)
    chk(f"{prefix}: CI low", doc["lo"], round(lo, 2), 0.005)
    chk(f"{prefix}: CI high", doc["hi"], round(hi, 2), 0.005)
    if "sign" in doc:
        chk(f"{prefix}: sign p", doc["sign"], round(sign_p(min(up, dn), up + dn), 2), 0.005)
    if "flip" in doc:
        chk(f"{prefix}: sign-flip p", doc["flip"], round(flip_p(d), 2), 0.01)
    if "median" in doc:
        chk(f"{prefix}: median", doc["median"], round(st.median(d), 2), 0.005)
    if "sd" in doc:
        chk(f"{prefix}: SD of network means", doc["sd"], round(st.stdev(d), 2), 0.01)


# ---------------------------------------------------------------- .56
E2 = H / "exp3_e2"
RT = H / "exp3_retest"
S59 = H / "exp3_e2_s59"


def md5_56():
    for f, m in (("retrain_exp.py", "f6d9bd053eb38cac4c6c7c0b67a9f76f"), ("exp3_e2_report.py", "96b8f109e7fd99b933bcdd9e8fab4c77"),
                 ("pairs10.py", "31edb653f720166605f91c3d3948a0c4"), ("whatworks.py", "f74270d8a9568b158a7cd87c8af3e205"),
                 ("retrain_exp_v1.py", "e715033763fe836ce2479a91de9c019b")):
        chk(f"md5 {f}", m, md5(H / "thesis_evidence" / f))


def exp3_5samples():
    b, w, o = load(E2 / "base"), load(E2 / "web_v1"), load(E2 / "originals")
    chk("Exp3 2ep s0-4: base jobs", 135, len(b))
    chk("Exp3 2ep s0-4: base trained", 125, sum(r["acc"] is not None for r in b))
    chk("Exp3 2ep s0-4: web trained", 121, sum(r["acc"] is not None for r in w))
    chk("Exp3 2ep s0-4: originals trained", "81/81", f"{sum(r['acc'] is not None for r in o)}/{len(o)}")
    pd_ = pair_diffs(b, w)
    d = [st.mean(x for _, x in v) for v in pd_.values()]
    netstats("web-base s0-4", d, dict(n=26, ud="12/14", mean=0.02, lo=-1.25, hi=1.36, sign=0.85, flip=0.98, sd=3.47))
    mb, mw, mo = mean_by_nn(b), mean_by_nn(w), mean_by_nn(o)
    for name, m, doc_mean, doc_up, doc_nounet in (("base", mb, -1.72, 6, -2.55), ("web", mw, -1.16, 9, -1.99)):
        diffs = {k: m[k] - mo[k] for k in m if k in mo}
        chk(f"{name} - original: mean", doc_mean, round(st.mean(diffs.values()), 2), 0.005)
        chk(f"{name} - original: networks above", doc_up, sum(x > 0 for x in diffs.values()))
        chk(f"{name} - original: without UNet2D", doc_nounet, round(st.mean(v for k, v in diffs.items() if k != "UNet2D"), 2), 0.01)
    chk("UNet2D base - original", 19.08, round(mb["UNet2D"] - mo["UNet2D"], 2), 0.005)
    chk("UNet2D web - original", 19.61, round(mw["UNet2D"] - mo["UNet2D"], 2), 0.005)
    for name, rows, doc in (("base", b, "75.44 InceptionV3"), ("web", w, "76.36 EfficientNet"), ("original", o, "77.52 GoogLeNet")):
        t = max((r for r in rows if r["acc"] is not None), key=lambda r: r["acc"])
        chk(f"best model {name}", doc, f"{t['acc']:.2f} {t['nn']}")
    g = [r for r in b + w if r["nn"] == "GoogLeNet"]
    chk("GoogLeNet trained in both arms", 0, sum(r["acc"] is not None for r in g))
    chk("GoogLeNet 'no attribute dim' errors", 7, sum("attribute 'dim'" in r["err"] for r in g))
    chk("GoogLeNet 'no attribute logits' errors", 1, sum("attribute 'logits'" in r["err"] for r in g))
    chk("GoogLeNet jobs without code", 2, sum(not r["code"] for r in g))


CHART = dict(MaxVit=12.50, RegNet=7.64, DPN107=6.98, FractalNet=5.81, AirNet=3.07, EfficientNet=2.93, MNASNet=2.52, VGG=1.83,
             DPN131=1.80, DPN68=1.59, MobileNetV3=1.13, InceptionV3=0.57, SqueezeNet=0.29, ShuffleNet=0.06,
             SwinTransformer=-0.13, VisionTransformer=-0.16, ComplexNet=-0.48, ConvNeXt=-0.91, UNet2D=-0.95, AlexNet=-1.12,
             ResNet=-1.68, DenseNet=-2.37, ICNet=-2.63, MobileNetV2=-2.68, BagNet=-3.26, BayesianNet=-3.92)


def exp3_10samples():
    pooled = {}
    for f in (E2, RT, S59):
        for nn, v in pair_diffs(load(f / "base"), load(f / "web_v1")).items():
            pooled.setdefault(nn, []).extend(x for _, x in v)
    chk("10 samples: pairs both trained", 227, sum(len(v) for v in pooled.values()))
    per = {k: st.mean(v) for k, v in pooled.items()}
    netstats("web-base s0-9", list(per.values()),
             dict(n=26, ud="14/12", mean=1.09, lo=-0.23, hi=2.58, sign=0.85, flip=0.15, median=0.18, sd=3.76))
    bad = [f"{k} doc {v:+.2f} here {per.get(k, float('nan')):+.2f}" for k, v in CHART.items() if abs(per.get(k, 99) - v) > 0.005]
    chk("chart: 26 per-network values", "all match", "all match" if not bad else "; ".join(bad))


def retest():
    pd_ = pair_diffs(load(RT / "base"), load(RT / "web_v1"))
    reg = [round(x, 2) for _, x in sorted(pd_["RegNet"])]
    chk("re-test RegNet pairs s5-9", [0.81, 6.24, 8.04, 2.66, 9.15], reg)
    chk("re-test RegNet mean", 5.38, round(st.mean(reg), 2), 0.01)
    for nn, doc, n in (("DPN107", 8.42, 3), ("AirNet", 2.76, 5), ("BagNet", 0.18, 5), ("BayesianNet", -1.97, 4)):
        chk(f"re-test {nn} mean (pairs)", f"{doc} ({n})", f"{st.mean(x for _, x in pd_[nn]):.2f} ({len(pd_[nn])})")
    p5 = pair_diffs(load(E2 / "base"), load(E2 / "web_v1"))
    for nn, doc in (("RegNet", 9.90), ("DPN107", 5.91), ("AirNet", 3.38), ("BagNet", -6.71), ("BayesianNet", -5.87)):
        chk(f"samples 0-4 {nn}", doc, round(st.mean(x for _, x in p5[nn]), 2), 0.005)
    web = [r for f in (E2, RT) for r in load(f / "web_v1") if r["nn"] == "RegNet"]
    base = [r for f in (E2, RT) for r in load(f / "base") if r["nn"] == "RegNet"]
    rx = re.compile(r"silu|swish", re.I)
    chk("RegNet web plans s0-9 with SiLU/Swish", "10/10", f"{sum(bool(rx.search(r['plan'])) for r in web)}/{len(web)}")
    chk("RegNet base plans s0-9 with SiLU/Swish", 0, sum(bool(rx.search(r["plan"])) for r in base))
    allp = [x for _, x in p5["RegNet"]] + [x for _, x in pd_["RegNet"]]
    chk("RegNet pairs s0-9 web > base", "10/10", f"{sum(x > 0 for x in allp)}/{len(allp)}")
    chk("sign test 10 of 10", 0.002, round(sign_p(0, 10), 3), 0.0005)


SPECS = [  # network, regex on the plan, arm filter, doc: count, min, max
    ("RegNet", r"silu|swish", "web_v1", 5, 2.1, 7.4), ("DPN107", r"group", "web_v1", 3, 6.5, 8.4),
    ("DenseNet", r"avgpool|average ?pool", None, 5, 3.6, 10.1), ("SqueezeNet", r"7 to 3", None, 6, 0.1, 7.1),
    ("SwinTransformer", r"patchmergingv2", None, 8, -27.2, 9.3), ("EfficientNet", r"silu\b.*\brelu", None, 4, -5.0, -2.7),
    ("ResNet", r"replace (the )?basicblock with (the )?bottleneck", None, 9, -15.6, -9.4),
    ("UNet2D", r"unet2dmodel with a simpler", None, 9, 17.3, 21.8)]
SIMPLIFY = re.compile(r"remov|fewer|reduc|simplif|shallow|smaller", re.I)


def whatworks():
    o = mean_by_nn(load(E2 / "originals"))
    rows = [dict(r, arm=a) for a in ("base", "web_v1") for r in load(E2 / a)]
    for nn, rx, arm, n, lo, hi in SPECS:
        m = [r for r in rows if r["nn"] == nn and r["acc"] is not None and re.search(rx, r["plan"], re.I)
             and (arm is None or r["arm"] == arm)]
        dl = sorted(round(r["acc"] - o[nn], 1) for r in m)
        got = f"{len(m)} jobs, {dl[0]:+.1f} to {dl[-1]:+.1f}, arms {sorted({r['arm'] for r in m})}" if m else "0 jobs"
        chk(f"what works {nn} /{rx}/", f"{n} jobs, {lo:+.1f} to {hi:+.1f}", got)
    plans = [r for r in rows if r["plan"]]
    k = sum(bool(SIMPLIFY.search(r["plan"])) for r in plans)
    chk("plans with simplify keywords (about 3/4)", "203/270", f"{k}/{len(rows)}")
    w = [r for r in rows if r["arm"] == "web_v1"]
    chk("web plans s0-4 with used_suggestion set", "21/135", f"{sum(r['used'] for r in w)}/{len(w)}")


def notes():
    n = json.loads((H / "web_alter_runs/extra_info_v1/extra_info.json").read_text())
    chk("web notes", 29, len(n))
    chk("notes mentioning Dropout", 11, sum("dropout" in v.lower() for v in n.values()))
    chk("notes starting with 'Add'", 29, sum(v.strip().lower().startswith("add") for v in n.values()))
    chk("notes mentioning Swish (RegNet; EfficientNet already has it)", "EfficientNet, RegNet",
        ", ".join(sorted(k.split("-")[0] for k, v in n.items() if "swish" in v.lower())))
    chk("notes mentioning 32x32 / resolution / image size", "none",
        ", ".join(k.split("-")[0] for k, v in n.items() if re.search(r"32|resolution|image size|small image", v, re.I)) or "none")


def session():
    a, b = [], []
    for arm in ("staged_base", "staged_web"):
        r1 = {r["B"]: r["acc"] for r in load(H / "web_alter_runs_exp3/rerun_oom" / arm)}
        r2 = {r["B"]: r["acc"] for r in load(H / "noise_56" / arm)}
        for k in r1:
            if r1[k] is not None and r2.get(k) is not None:
                a.append(r1[k])
                b.append(r2[k])
    d = [y - x for x, y in zip(a, b)]
    chk("session effect: models trained twice", 19, len(d))
    chk("session effect: lower the second time", 16, sum(x < 0 for x in d))
    chk("session effect: mean difference", -1.7, round(st.mean(d), 1), 0.05)
    chk("session effect: SD of differences", 2.8, round(st.stdev(d), 1), 0.05)


def gain_56():
    one, two = mean_by_nn(load(H / "exp3_originals_56")), mean_by_nn(load(E2 / "originals"))
    g = {k: two[k] - one[k] for k in two if k in one}
    lo, hi = min(g, key=g.get), max(g, key=g.get)
    chk("originals .56 1->2 epochs: networks", "21 (counted mid-run)", len(g))
    chk("originals .56 1->2 epochs: mean gain", "10.2 (21 networks)", round(st.mean(g.values()), 1))
    chk("originals .56: all positive", True, all(x > 0 for x in g.values()))
    chk("originals .56: range", "DPN68 +3.4 .. MNASNet +21.8", f"{lo} {g[lo]:+.1f} .. {hi} {g[hi]:+.1f}")


# ---------------------------------------------------------------- .57
OR = H / "oracle"
A = ["RegNet", "DenseNet", "SqueezeNet", "SwinTransformer", "DPN107"]
B = ["ResNet", "AlexNet", "VGG", "ShuffleNet", "MobileNetV2", "DPN68", "DPN131", "BagNet"]
FOLLOW = {"RegNet": r"silu|swish", "DenseNet": r"avgpool|average ?pool", "SqueezeNet": r"kernel size 3|7 to 3|3x3",
          "SwinTransformer": r"patchmergingv2", "DPN107": r"standard conv|regular conv|groups"}
FOLLOW_B = r"silu|swish|avgpool|averagepool|average ?pool|3x3|kernel size of 3|kernel size 3"


def md5_57():
    chk("md5 retrain_exp.py (.57)", "f6d9bd053eb38cac4c6c7c0b67a9f76f", md5(H / "thesis_evidence/retrain_exp.py"))
    chk("md5 oracle_report.py (.57)", "312fc8259bc1832084b6992c604df78f", md5(H / "thesis_evidence/oracle_report.py"))


def oracle():
    for run, extra in (("gen_base", 0), ("gen_oracle", 65)):
        m = json.loads((OR / run / "run_meta.json").read_text())
        chk(f"oracle {run} prompts_md5", "171cf37d3c7bb111733add198ac02cfc", m.get("prompts_md5"))
        chk(f"oracle {run} with_extra_info", extra, m.get("with_extra_info"))
    b, o = load(OR / "e2/base"), load(OR / "e2/oracle")
    chk("oracle: base trained", "61/65", f"{sum(r['acc'] is not None for r in b)}/{len(b)}")
    chk("oracle: oracle trained", "63/65", f"{sum(r['acc'] is not None for r in o)}/{len(o)}")
    chk("oracle: base plans with used_suggestion set", "21/65", f"{sum(r['used'] for r in b)}/{len(b)}")
    chk("oracle: oracle plans with used_suggestion set", "12/65", f"{sum(r['used'] for r in o)}/{len(o)}")
    prom = [r for r in load(OR / "gen_oracle")]
    has = sum("WEB RESEARCH SUGGESTIONS" in ((json.loads(r["s1"].read_text()).get("log") or [{}])[0].get("user", ""))
              for r in prom if r["s1"].exists())
    chk("oracle prompts containing the note", "65/65", f"{has}/{len(prom)}")
    pdf = pair_diffs(b, o)
    per = {k: st.mean(x for _, x in v) for k, v in pdf.items()}
    docA = dict(RegNet=3.27, DenseNet=-0.83, SqueezeNet=0.06, SwinTransformer=1.97, DPN107=-3.20)
    docB = dict(ResNet=4.09, AlexNet=-1.68, VGG=7.90, ShuffleNet=6.11, MobileNetV2=1.11, DPN68=-0.33, DPN131=-1.48, BagNet=9.03)
    for k, v in {**docA, **docB}.items():
        chk(f"oracle - base {k}", v, round(per[k], 2), 0.005)
    netstats("oracle part A", [per[k] for k in A], dict(n=5, ud="3/2", mean=0.25, lo=-1.69, hi=2.19))
    netstats("oracle part B", [per[k] for k in B], dict(n=8, ud="5/3", mean=3.09, lo=0.38, hi=5.90, flip=0.11))
    for nn in ("VGG", "ShuffleNet", "SwinTransformer"):
        chk(f"oracle {nn} pairs", {"VGG": "+9.3 +4.3 +11.2 +8.5 +6.2", "ShuffleNet": "+8.4 +6.1 +7.8 +1.8 +6.5",
                                   "SwinTransformer": "+18.1 -16.8 +6.4 +0.2"}[nn],
            " ".join(f"{x:+.1f}" for _, x in sorted(pdf[nn])))
    for nn in A + B:
        rx = FOLLOW.get(nn, FOLLOW_B)
        hits = [r["sample"] for r in o if r["nn"] == nn and re.search(rx, r["plan"], re.I)]
        doc = {"RegNet": 0, "DenseNet": 0, "SqueezeNet": "2 (docs) or 3", "SwinTransformer": 5, "DPN107": 0, "ResNet": 0,
               "AlexNet": 5, "VGG": 5, "ShuffleNet": 5, "MobileNetV2": "about 3", "DPN68": 0, "DPN131": 0, "BagNet": 4}[nn]
        out("INFO", f"oracle plans following the note, {nn} /{rx}/", doc, f"{len(hits)} (samples {hits})")


def pilot():
    P = H / "pilot5_runs"
    print("pilot5_runs folders:", sorted(p.name for p in P.iterdir() if p.is_dir()), flush=True)
    arms = {"base": "base", "self": "self", "web v2": "web", "web v1": "web_v1"}
    doc1 = {"base": (30, 0.480, 0.412, 2.0), "self": (32, 0.434, 0.397, -3.3), "web v2": (27, 0.448, 0.346, -4.4),
            "web v1": (32, 0.467, 0.427, -0.2)}
    om1 = mean_by_nn(load(P / "originals"))
    rows = {}
    for name, folder in arms.items():
        r = load(P / folder)
        rows[name] = r
        ok = [x for x in r if x["acc"] is not None]
        t, m, m0, pv = doc1[name]
        chk(f"pilot 1ep {name}: trained", t, len(ok))
        chk(f"pilot 1ep {name}: mean accuracy", m, round(st.mean(x["acc"] for x in ok) / 100, 3), 0.0005)
        chk(f"pilot 1ep {name}: failed = 0", m0, round(sum(x["acc"] or 0 for x in r) / len(r) / 100, 3), 0.0005)
        chk(f"pilot 1ep {name}: paired vs original", pv, round(st.mean(x["acc"] - om1[x["nn"]] for x in ok), 1), 0.05)
    mb, mv = mean_by_nn(rows["base"]), mean_by_nn(rows["web v1"])
    d = [mv[k] - mb[k] for k in mb if k in mv]
    chk("pilot 1ep v1 - base (network means)", "-1.6, higher 4 of 7", f"{st.mean(d):+.1f}, higher {sum(x > 0 for x in d)} of {len(d)}")
    pr = [x for v in pair_diffs(rows["base"], rows["web v1"]).values() for _, x in v]
    chk("pilot 1ep v1 vs base pairs better/worse", "9/19 of 28", f"{sum(x > 0 for x in pr)}/{sum(x < 0 for x in pr)} of {len(pr)}")
    om2 = mean_by_nn(load(P / "e2_originals"))
    r2 = {n: load(P / f"e2_{f}") for n, f in (("base", "base"), ("web v1", "web_v1"), ("web v2", "web"))}
    for n, doc in (("base", -1.6), ("web v1", -0.9), ("web v2", -3.3)):
        ok = [x for x in r2[n] if x["acc"] is not None]
        chk(f"pilot 2ep {n}: paired vs original", doc, round(st.mean(x["acc"] - om2[x["nn"]] for x in ok), 1), 0.05)
    b2 = mean_by_nn(r2["base"])
    for n, doc in (("web v1", "+1.4, higher 5 of 7"), ("web v2", "-1.8")):
        m = mean_by_nn(r2[n])
        d = [m[k] - b2[k] for k in b2 if k in m]
        got = f"{st.mean(d):+.1f}, higher {sum(x > 0 for x in d)} of {len(d)}" if n == "web v1" else f"{st.mean(d):+.1f}"
        chk(f"pilot 2ep {n} - base (network means)", doc, got)


def main():
    if (E2 / "base").exists():
        section(".56 checks")
        for f in (md5_56, exp3_5samples, exp3_10samples, retest, whatworks, notes, session, gain_56):
            guard(f)
    if (OR / "e2").exists():
        section(".57 checks")
        for f in (md5_57, oracle, pilot):
            guard(f)
    print(f"\nSUMMARY: OK {N_OK} | DIFF {N_DIFF} | SKIP {N_SKIP}  (INFO lines are for reading, not counted)")


if __name__ == "__main__":
    main()
