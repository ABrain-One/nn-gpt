"""E22 report (analysis fixed in E22_protocol.md). Standard library only. Run once, after E22c (or after the decision
if nothing was accepted).

Usage: python3 e22_report.py ROOT [E22C_DIR]
  PRIMARY A (E22c, fresh session, 10 vs 10): accepted candidate - record, Welch 95% -> "beats the record" if CI > 0;
            Dr. Ignatov's goal: "+1 point" if D >= 1.00, "+1 point with confidence" if the lower bound >= 1.00.
  PRIMARY B (screening): mean delta(web) - mean delta(noweb), delta = proposal's 1-epoch accuracy - mean of the record's
            2 trainings in the same round, pooled over the 3 rounds, Welch 95% -> "web raises screen accuracy" if CI > 0,
            "lowers it" if CI < 0, else "no difference shown".
  Secondary: per arm and round valid / trained / above the record; best single screen; the verification (means, the
            decision and D [CI] from decision.json); best verified web candidate - best verified noweb candidate;
            provenance (web: proposals with verified quotes, quotes per proposal, distinct domains; the accepted model's
            quotes); technique words in the reasons per arm.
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
E22C = Path(sys.argv[2]).expanduser() if len(sys.argv) > 2 else None
TT = [(1, 12.706), (2, 4.303), (3, 3.182), (4, 2.776), (5, 2.571), (6, 2.447), (7, 2.365), (8, 2.306), (9, 2.262),
      (10, 2.228), (12, 2.179), (15, 2.131), (20, 2.086), (30, 2.042), (60, 2.000), (120, 1.980)]
TECH = {"self-attention": r"self-attention|multihead|multi-head|attention", "cross-attention": r"cross-attention",
        "gating": r"\bgat(e|ed|ing)\b", "multi-scale / intermediate stages": r"multi-scale|multiscale|intermediate|pyramid",
        "squeeze-excitation": r"squeeze|excitation|\bse\b", "transformer": r"transformer", "bilinear": r"bilinear"}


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


print("E22 report\n")
if E22C and (E22C / "run_order.txt").is_file():
    runs = {r: run_accs(E22C, r) for r in (E22C / "run_order.txt").read_text().split()}
    print("PRIMARY A (E22c, fresh session):")
    for r, v in runs.items():
        print(f"  {r:12s} n {len(v):2d} mean {st.mean(v):6.2f} sd {st.stdev(v):5.2f}")
    for r in runs:
        if r != "record":
            d, lo, hi = welch(runs[r], runs["record"])
            print(f"  {r} - record {d:+.2f} [{lo:+.2f}, {hi:+.2f}] -> "
                  + ("beats the record" if lo > 0 else "not shown")
                  + ("; +1 point with confidence" if lo >= 1 else "; +1 point" if d >= 1 else ""))
else:
    print("PRIMARY A: not tested (no E22c)")

delta = {"web": [], "noweb": []}
print("\nScreening per round (valid / trained / above the record's mean):")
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

V = ROOT / "verify"
if (V / "run_order.txt").is_file():
    runs = {r: run_accs(V, r) for r in (V / "run_order.txt").read_text().split()}
    print("\nVerification (10 each): " + ", ".join(f"{r} {st.mean(v):.2f}" for r, v in runs.items() if v))
    dec = json.loads((ROOT / "decision.json").read_text()) if (ROOT / "decision.json").is_file() else {}
    if dec:
        print(f"  decision: {'ACCEPTED ' + dec.get('best', '') if dec.get('accepted') else 'not accepted'}; "
              f"best {dec.get('best')} D {dec.get('D', float('nan')):+.2f} [{dec.get('lo', float('nan')):+.2f}, "
              f"{dec.get('hi', float('nan')):+.2f}]")
    bw = max((r for r in runs if r.startswith("web") and len(runs[r]) > 1), key=lambda r: st.mean(runs[r]), default=None)
    bn = max((r for r in runs if r.startswith("noweb") and len(runs[r]) > 1), key=lambda r: st.mean(runs[r]), default=None)
    if bw and bn:
        d, lo, hi = welch(runs[bw], runs[bn])
        print(f"  best web {bw} - best noweb {bn}: {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")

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
dec = json.loads((ROOT / "decision.json").read_text()) if (ROOT / "decision.json").is_file() else {}
if dec.get("accepted") and sel.get(dec["best"]):
    src = Path(sel[dec["best"]]["source"])
    print(f"  accepted model {dec['best']} from {src}:")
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
