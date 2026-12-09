"""E18 results after E18c (descriptive part of E18_protocol.md, plus the diagnosis hypotheses of 20 Nov 00:30).

Usage (on .56): python3 e18_results.py E18_ROOT DEEP_CSV [DEEP_CSV ...]
1. Per generation: per round the screen accuracy of the base and of the proposals (n, best, median); verification
   means (base, cand_1, cand_2), the decision and its D [95% CI] from decision.json.
2. Winner's curse: screen accuracy of each finalist (selection.json) against its verified mean.
3. Hypotheses, on screen accuracy minus the base's screen accuracy in the same round (removes session drift):
   Spearman rho with conv layers, parameters, multiply-adds, similarity to parents, similarity to the base; mean by
   fractal join yes/no; mean by the most common block set vs all others. DEEP_CSV rows (e18_deep.py) are joined by
   (label, round, B); labels E18_g<G>.
"""
import ast
import csv
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).expanduser()


def acc_of(f):
    p = json.loads(f.read_text())["eval_args"]["prm"]
    p = p if isinstance(p, dict) else ast.literal_eval(p)
    return p["accuracy"] * 100


def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y):
    if len(x) < 4:
        return float("nan")
    rx, ry = rank(x), rank(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


screen = {}  # (label, round, B) -> delta to the base's screen in the same round
print("1. Generations")
for g in range(1, 6):
    E = ROOT / f"g{g}"
    print(f"\n  g{g}:")
    for r in range(1, 5):
        S = E / "screen" / f"r{r}"
        base = [acc_of(f) for f in (S / "record").glob("synth_nn/B*/eval_info.json")]
        props = {int(f.parent.name[1:]): acc_of(f) for f in (S / "s3").glob("synth_nn/B*/eval_info.json")}
        b = st.mean(base) if base else float("nan")
        for B, a in props.items():
            screen[(f"E18_g{g}", r, f"B{B}")] = (a, a - b)
        v = sorted(props.values())
        print(f"    round {r}: base screen {b:6.2f} | proposals {len(v):2d}, best {v[-1]:6.2f}, median "
              f"{st.median(v):6.2f}, above base {sum(x > b for x in v)}" if v else f"    round {r}: no proposals")
    d = json.loads((E / "decision.json").read_text())
    m = d.get("mean", {})
    sel = json.loads((E / "selection.json").read_text())["selected"]
    print("    verify: " + ", ".join(f"{k} {v:.2f} (n {d['n'][k]})" for k, v in m.items())
          + f" | {'ACCEPTED' if d['accepted'] else 'not accepted'}: {d.get('best')} D {d.get('D', float('nan')):+.2f} "
          f"[{d.get('lo', float('nan')):+.2f}, {d.get('hi', float('nan')):+.2f}]")
    print("    winner's curse: " + ", ".join(f"{k} screen {s['screen_acc']:.2f} -> verified {m.get(k, float('nan')):.2f} "
                                          f"(r{s['round']} {s['B'] if 'B' in s else ''})" for k, s in sel.items() if s))

rows = []
for f in sys.argv[2:]:
    for r in csv.DictReader(open(Path(f).expanduser())):
        k = (r["label"], int(r["round"]), r["B"])
        if k in screen and r.get("convs"):
            r["acc"], r["delta"] = screen[k]
            rows.append(r)
print(f"\n3. Hypotheses ({len(rows)} designs with structure and screen accuracy; delta = accuracy - base screen, same round)")
if rows:
    dl = [r["delta"] for r in rows]
    for key in ("convs", "params", "mmacs", "sim_parent_max", "sim_base", "max_width"):
        pairs = [(float(r[key]), r["delta"]) for r in rows if r.get(key) not in ("", "nan", None)
                 and float(r[key]) == float(r[key])]
        if pairs:
            print(f"  Spearman(delta, {key:14s}) = {spearman([p[0] for p in pairs], [p[1] for p in pairs]):+.2f} (n {len(pairs)})")
    fr = [r["delta"] for r in rows if "fractal" in r["blocks"].split()]
    nf = [r["delta"] for r in rows if "fractal" not in r["blocks"].split()]
    print(f"  fractal join: yes n {len(fr)} mean delta {st.mean(fr):+.2f} median {st.median(fr):+.2f} | "
          f"no n {len(nf)} mean {st.mean(nf):+.2f} median {st.median(nf):+.2f}" if fr and nf else "  fractal split: n/a")
    common = max({r["blocks"] for r in rows}, key=lambda b: sum(r["blocks"] == b for r in rows))
    a = [r["delta"] for r in rows if r["blocks"] == common]
    o = [r["delta"] for r in rows if r["blocks"] != common]
    print(f"  most common block set [{common}]: n {len(a)} mean {st.mean(a):+.2f} | others n {len(o)} mean "
          f"{st.mean(o):+.2f}" if a and o else "")
    q = sorted(rows, key=lambda r: float(r["convs"]))
    k = len(q) // 3
    for name, part in (("shallowest third", q[:k]), ("middle third", q[k:2 * k]), ("deepest third", q[2 * k:])):
        print(f"  {name:16s} convs {float(part[0]['convs']):.0f}-{float(part[-1]['convs']):.0f}: mean delta "
              f"{st.mean(r['delta'] for r in part):+.2f}, share above base {sum(r['delta'] > 0 for r in part)}/{len(part)}")
    top = sorted(rows, key=lambda r: -r["acc"])[:8]
    print("  top 8 by screen accuracy: " + "; ".join(
        f"{r['label']} r{r['round']} {r['B']} {r['acc']:.2f} ({float(r['params']) / 1e6:.2f}M, {r['convs']} convs, "
        f"[{r['blocks']}])" for r in top))
