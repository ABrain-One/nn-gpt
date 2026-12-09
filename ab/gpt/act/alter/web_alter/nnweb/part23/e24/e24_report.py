"""E24 report (analysis fixed in E24_protocol.md). Standard library only. Run once, after E24c (or after the decision
if nothing was accepted).

Usage: python3 e24_report.py ROOT
  PRIMARY A (10 epochs): the decision (e18_decide.py on the verification, 4 vs 4: the better candidate - the record,
            Welch 95%); if accepted, E24c (fresh session, 4 vs 4): "beats the record's recipe" if its CI > 0. Also
            the candidate's mean against Dr. Ignatov's target 97.75 (record 96.75 + 1 point): "reaches 97.75" if the
            mean >= 97.75, "with confidence" if the lower 95% bound of the mean >= 97.75.
  PRIMARY B (screening, 2 epochs): mean delta(web) - mean delta(noweb), delta = proposal - mean of the record's 2
            trainings in the same round, pooled over the 2 rounds, Welch 95% -> "web raises screen accuracy" if CI > 0,
            "lowers it" if CI < 0, else "no difference shown".
  Secondary: per arm and round valid / trained / above the record; best single screen; verification and E24c means;
            median test accuracy after epochs 1, 2, 5, 10 (training_summary.json) and best epoch per run; provenance
            (web: proposals with verified quotes, quotes per proposal, distinct domains; the accepted recipe's quotes);
            technique words in the reasons per arm.
"""
import ast
import json
import math
import re
import statistics as st
import sys
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(sys.argv[1]).expanduser()
E24C = ROOT / "E24c"
TT = [(1, 12.706), (2, 4.303), (3, 3.182), (4, 2.776), (5, 2.571), (6, 2.447), (7, 2.365), (8, 2.306), (9, 2.262),
      (10, 2.228), (12, 2.179), (15, 2.131), (20, 2.086), (30, 2.042), (60, 2.000), (120, 1.980)]
TECH = {"warm-up": r"warm.?up", "cosine / schedule": r"cosine|schedul|one.?cycle|onecycle", "layer-wise lr":
        r"layer.?wise|discriminative|differential|llrd|per.?layer|lower learning rate", "label smoothing": r"label smooth",
        "EMA / averaging": r"\bema\b|exponential moving|swa\b|weight averag", "mixup / cutmix": r"mixup|cutmix",
        "freezing": r"freez", "AdamW / other optimiser": r"adamw|\badam\b|lamb|lion|sam\b|sharpness", "nesterov": r"nesterov"}


def tq(df):
    return [v for k, v in TT if df >= k][-1] if df >= 1 else TT[0][1]


def welch(a, b):
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan"), float("nan")
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1
    d = st.mean(a) - st.mean(b)
    return d, d - tq(df) * se, d + tq(df) * se


def acc(d):
    f = d / "eval_info.json"
    if not f.is_file():
        return None
    p = json.loads(f.read_text())["eval_args"]["prm"]
    p = p if isinstance(p, dict) else ast.literal_eval(p)
    over = json.loads((d / "prm_override.json").read_text())
    return p["accuracy"] * 100 if all(p.get(k) == v for k, v in over.items()) else None


def run_accs(S, run):
    return [x for x in (acc(d) for d in sorted((S / run / "synth_nn").glob("B*"))) if x is not None]


def curves(S, run):
    out = []
    for d in sorted((S / run / "synth_nn").glob("B*")):
        f = d / "training_summary.json"
        if acc(d) is not None and f.is_file():
            ta = json.loads(f.read_text()).get("learning_curves", {}).get("test_accuracy", [])
            out.append([x * 100 if x <= 1 else x for x in ta])
    return out


def describe(S, title):
    runs = {r: run_accs(S, r) for r in (S / "run_order.txt").read_text().split()}
    print(title)
    for r, v in runs.items():
        cs = curves(S, r)
        pts = ", ".join(f"e{e} {st.median([c[e - 1] for c in cs if len(c) >= e]):.2f}" for e in (1, 2, 5, 10)
                        if any(len(c) >= e for c in cs))
        bests = ", ".join(f"{max(c):.2f}@{c.index(max(c)) + 1}" for c in cs)
        print(f"  {r:13s} n {len(v)} mean {st.mean(v) if v else float('nan'):6.2f} sd "
              f"{st.stdev(v) if len(v) > 1 else float('nan'):5.2f}  " + " ".join(f"{x:.2f}" for x in v)
              + f" | median curve {pts} | best epoch {bests}")
    return runs


def target(v, name):
    if len(v) < 2:
        return
    m, se = st.mean(v), st.stdev(v) / math.sqrt(len(v))
    lo = m - tq(len(v) - 1) * se
    print(f"  {name} mean {m:.2f} (lower 95% bound {lo:.2f}) vs target 97.75 -> "
          + ("reaches 97.75 with confidence" if lo >= 97.75 else "reaches 97.75" if m >= 97.75 else "below 97.75"))


print("E24 report (recipe researcher)\n")
dec = json.loads((ROOT / "decision.json").read_text()) if (ROOT / "decision.json").is_file() else {}
V = ROOT / "verify"
if (V / "run_order.txt").is_file():
    runs = describe(V, "Verification (10 epochs, 4 each):")
    if dec:
        print(f"  decision: {'ACCEPTED ' + dec.get('best', '') if dec.get('accepted') else 'NOT ACCEPTED'}; best "
              f"{dec.get('best')} - record {dec.get('D', float('nan')):+.2f} [{dec.get('lo', float('nan')):+.2f}, "
              f"{dec.get('hi', float('nan')):+.2f}]")
        if dec.get("best"):
            target(runs[dec["best"]], dec["best"])
        target(runs.get("record", []), "record (10 epochs)")
    if len(runs.get("web_cand_1", [])) > 1 and len(runs.get("noweb_cand_1", [])) > 1:
        d, lo, hi = welch(runs["web_cand_1"], runs["noweb_cand_1"])
        print(f"  web_cand_1 - noweb_cand_1: {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
if (E24C / "run_order.txt").is_file():
    runs = describe(E24C, "\nPRIMARY A (E24c, fresh session, 10 epochs, 4 each):")
    for r in runs:
        if r != "record":
            d, lo, hi = welch(runs[r], runs["record"])
            print(f"  {r} - record {d:+.2f} [{lo:+.2f}, {hi:+.2f}] -> "
                  + ("beats the record's recipe" if lo > 0 else "not shown"))
            target(runs[r], r)
else:
    print("\nPRIMARY A: no E24c (" + ("verification not accepted" if dec else "no decision yet") + ")")

delta = {"web": [], "noweb": []}
print("\nScreening per round, 2 epochs (valid / trained / above the record's mean):")
for rd in sorted((p for p in ROOT.glob("r*") if re.fullmatch(r"r\d+", p.name)), key=lambda p: int(p.name[1:])):
    S = rd / "screen"
    if not S.is_dir():
        continue
    rec = run_accs(S, "record")
    rm = st.mean(rec) if rec else None
    line = []
    for arm in ("web", "noweb"):
        valid = sum(1 for d in (rd / f"gen_{arm}" / "synth_nn").glob("B*") if (d / "new_nn.py").is_file())
        a = run_accs(S, arm)
        if rm is not None:
            delta[arm] += [x - rm for x in a]
        line.append(f"{arm} {valid} / {len(a)} / {sum(x > rm for x in a) if rm is not None else '-'}"
                    + (f", best {max(a):.2f}" if a else ""))
    print(f"  {rd.name}: record {rm:.2f} (n {len(rec)}) | " + " | ".join(line) if rm is not None else f"  {rd.name}: no record")
d, lo, hi = welch(delta["web"], delta["noweb"])
print(f"\nPRIMARY B: mean screen delta web - noweb = {d:+.2f} [{lo:+.2f}, {hi:+.2f}] (n web {len(delta['web'])}, "
      f"noweb {len(delta['noweb'])}) -> " + ("web raises screen accuracy" if lo > 0 else "web lowers screen accuracy"
                                              if hi < 0 else "no difference shown"))
for arm in ("web", "noweb"):
    v = delta[arm]
    if v:
        print(f"  {arm}: mean delta {st.mean(v):+.2f}, median {st.median(v):+.2f}, above the record {sum(x > 0 for x in v)}/{len(v)}")

print("\nProvenance (web arm):")
nq, doms, withq = [], set(), 0
for g in sorted(ROOT.glob("r*/gen_web/synth_nn/B*")):
    f = g / "evidence.json"
    if (g / "new_nn.py").is_file() and f.is_file():
        ev = json.loads(f.read_text())
        withq += bool(ev)
        nq.append(len(ev))
        doms |= {urlparse(e["url"]).netloc for e in ev}
print(f"  valid web proposals with verified quotes {withq}; quotes per proposal mean "
      f"{st.mean(nq) if nq else 0:.1f}; distinct domains {len(doms)}")
sel = json.loads((ROOT / "selection.json").read_text())["selected"] if (ROOT / "selection.json").is_file() else {}
if dec.get("accepted") and sel.get(dec["best"]):
    src = Path(sel[dec["best"]]["source"])
    print(f"  accepted recipe {dec['best']} from {src}:")
    for e in (json.loads((src / "evidence.json").read_text()) if (src / "evidence.json").is_file() else []):
        print(f"    - {e['change'][:100]} | \"{e['quote'][:140]}\" | {e['url']}")
print("\nTechnique words in the reasons (share of valid proposals):")
for arm in ("web", "noweb"):
    rs = []
    for g in ROOT.glob(f"r*/gen_{arm}/synth_nn/B*"):
        if (g / "new_nn.py").is_file() and (g / "full_output.txt").is_file():
            r = re.findall(r"<reason>(.*?)</reason>", (g / "full_output.txt").read_text(errors="replace"), re.S)
            rs.append(r[-1].lower() if r else "")
    print(f"  {arm} (n {len(rs)}): " + ", ".join(f"{k} {100 * sum(bool(re.search(p, x)) for x in rs) / max(1, len(rs)):.0f}%"
                                               for k, p in TECH.items()))
