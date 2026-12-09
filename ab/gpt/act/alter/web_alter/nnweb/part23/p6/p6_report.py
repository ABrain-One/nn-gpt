"""P6 report (= p5_report.py 62609e50 with: similarity also to the base; verification runs record, base, cand_1, cand_2;
the decision against the record and the best candidate against the base). Original: P5 report for one arm (protocol P5_protocol.md), printed once at the end; also runs on the P2 folder (plain arm
without thinking). Usage: python3 p5_report.py ROOT [RECORD_97.py]
Writes ROOT/summary.json (one entry per proposal, for p5_compare.py) and ROOT/cot/r<R>_B<i>.txt (the saved reasoning).
Per arm: proposals, declined, with code, passed checks, screened; essential change = code similarity to the record
(NN Dataset measure, p5_sim.py) and its bands; diversity = mean pairwise similarity of the screened designs (lower =
more diverse); backbones; screen accuracy (one training each) mean and max, and minus the record screened in the same
round; verification (record, cand_1, cand_2, 10 each), e18_decide.py's decision, P5c if built (as p2_report.py)."""
import ast
import itertools
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p5_sim  # noqa: E402

ROOT = Path(sys.argv[1]).expanduser()
REC = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parent / "record_97.py").read_text()
BASE = (ROOT / "g1" / "bar" / "new_nn.py").read_text()
E = ROOT / "g1"
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}
BB = re.compile(r"""(?:models\.(?!get_model)|get_model\(\s*["']|TorchVision\(\s*["'])([a-z][a-z0-9_]+)""")


def prm_of(f):
    p = json.loads(f.read_text())["eval_args"]["prm"]
    return p if isinstance(p, dict) else ast.literal_eval(p)


def acc_if_ok(d):
    f = d / "eval_info.json"
    if not f.is_file():
        return None
    p, over = prm_of(f), json.loads((d / "prm_override.json").read_text())
    return p["accuracy"] * 100 if all(p.get(k) == x for k, x in over.items()) else None


def welch(a, b):
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1
    d = st.mean(a) - st.mean(b)
    t = T95[max(1, min(20, int(df)))]
    return d, d - t * se, d + t * se


rows, cot = [], ROOT / "cot"
cot.mkdir(exist_ok=True)
for r in (1, 2, 3, 4):
    g = E / "gen" / f"r{r}_s3"
    rec_scr = acc_if_ok(E / "screen" / f"r{r}" / "record" / "synth_nn" / "B0")
    for d in sorted(list(g.glob("synth_nn/B*")) + list(g.glob("failed/B*")), key=lambda p: int(p.name[1:])):
        att = json.loads((d / "attempts.json").read_text()) if (d / "attempts.json").is_file() else []
        tr = json.loads((d / "transcript.json").read_text()) if (d / "transcript.json").is_file() else []
        sm = [a for a in att if a.get("stage") == "smoke"]
        code = (d / "new_nn.py").read_text() if (d / "new_nn.py").is_file() else None
        reasoning = "\n\n----- next answer -----\n\n".join(t.get("reasoning", "") for t in tr if t.get("reasoning"))
        if reasoning:
            (cot / f"r{r}_{d.name}.txt").write_text(reasoning)
        passed = bool(sm and sm[-1].get("ok") is True)
        scr = acc_if_ok(E / "screen" / f"r{r}" / "s3" / "synth_nn" / d.name) if passed else None
        rows.append(dict(round=r, B=d.name, declined=any(a.get("stage") == "declined" for a in att),
                         code=code is not None, passed=passed,
                         gate_fail=sum("not an essential change" in str(a.get("error", "")) for a in sm),
                         jacc_record=round(p5_sim.jaccard(REC, code), 4) if code else None,
                         jacc_base=round(p5_sim.jaccard(BASE, code), 4) if code else None,
                         params=sm[-1].get("params") if sm else None,
                         max_sim_dataset=sm[-1].get("max_sim_dataset") if sm else None,
                         backbones=sorted(set(BB.findall(code))) if code else [],
                         screen=scr, record_screen=rec_scr, reasoning_chars=len(reasoning),
                         reason=re.findall(r"<reason>(.*?)</reason>", tr[-1]["answer"], re.S)[-1].strip()[:600]
                         if tr and "<reason>" in tr[-1]["answer"] else ""))
(ROOT / "summary.json").write_text(json.dumps(rows, indent=1))

print(f"P6 report: {ROOT.name} (pretrained record, training fixed to the record's; 1 epoch, CIFAR-10)\n")
scr = [x for x in rows if x["screen"] is not None]
print(f"proposals {len(rows)}; declined (empty <nn>) {sum(x['declined'] for x in rows)}; with code "
      f"{sum(x['code'] for x in rows)}; passed all checks {sum(x['passed'] for x in rows)}; screened {len(scr)}; "
      f"essential-gate failures (attempts) {sum(x['gate_fail'] for x in rows)}")
J = [x["jacc_record"] for x in scr]
if J:
    print(f"similarity to the record (screened designs): mean {st.mean(J):.3f} median {st.median(J):.3f} "
          f"min {min(J):.3f} max {max(J):.3f}")
    print(f"similarity to the base (P5 forced cand_1): mean {st.mean(x['jacc_base'] for x in scr):.3f}")
    print("  bands: " + ", ".join(f"{b} {sum(p5_sim.band(j) == b for j in J)}" for b, _, _ in p5_sim.BANDS))
    sh = {i: p5_sim.shingles((E / "gen" / f"r{x['round']}_s3" / "synth_nn" / x["B"] / "new_nn.py").read_text())
          for i, x in enumerate(scr)}
    pw = [p5_sim.jaccard(sh[i], sh[k]) for i, k in itertools.combinations(sh, 2)]
    if pw:
        print(f"diversity: mean pairwise similarity of screened designs {st.mean(pw):.3f} (lower = more diverse)")
    bbs = {}
    for x in scr:
        for b in x["backbones"]:
            bbs[b] = bbs.get(b, 0) + 1
    print("backbones (screened designs using each): " + ", ".join(f"{b} {n}" for b, n in sorted(bbs.items(),
                                                                                               key=lambda t: -t[1])))
    S = [x["screen"] for x in scr]
    D = [x["screen"] - x["record_screen"] for x in scr if x["record_screen"] is not None]
    print(f"screen accuracy (one training each): mean {st.mean(S):.2f} max {max(S):.2f}; minus the base screened in the same "
          f"round: mean {st.mean(D):+.2f} max {max(D):+.2f}; above the record {sum(d > 0 for d in D)} of {len(D)}")
    print("base screened per round: " + ", ".join(
        f"r{r} {next((x['record_screen'] for x in rows if x['round'] == r and x['record_screen']), float('nan')):.2f}"
        for r in (1, 2, 3, 4)))
    print("top 5 by screen: " + "; ".join(f"r{x['round']} {x['B']} {x['screen']:.2f} sim {x['jacc_record']:.2f} "
                                         f"{'+'.join(x['backbones'])}" for x in sorted(scr, key=lambda t: -t['screen'])[:5]))
sel = json.loads((E / "selection.json").read_text())
print("\nselection:", json.dumps(sel["selected"]))
order = (E / "verify" / "run_order.txt").read_text().split()
acc = {run: [a for a in (acc_if_ok(d) for d in sorted((E / "verify" / run / "synth_nn").glob("B*")))
             if a is not None] for run in order}
print("Verification (one session):")
for run, v in acc.items():
    print(f"  {run:12s} n={len(v):2d}" + (f" mean {st.mean(v):.2f} sd {st.stdev(v):.2f} min {min(v):.2f} max "
                                         f"{max(v):.2f}" if len(v) > 1 else ""))
dec = json.loads((E / "decision.json").read_text())
print(f"  decision (e18_decide.py): {'ACCEPTED' if dec['accepted'] else 'NOT ACCEPTED'}; best {dec.get('best')}, "
      f"D vs record {dec.get('D', float('nan')):+.2f} [{dec.get('lo', float('nan')):+.2f}, {dec.get('hi', float('nan')):+.2f}]; "
      f"vs base {dec.get('D_base', float('nan')):+.2f} [{dec.get('lo_base', float('nan')):+.2f}, {dec.get('hi_base', float('nan')):+.2f}]")
C = ROOT / "P6c"
if C.exists():
    a = {run: [v for v in (acc_if_ok(d) for d in sorted((C / run / "synth_nn").glob("B*"))) if v is not None]
         for run in ("record", "p6_accepted")}
    print("\nP6c confirmation (fresh session):")
    for run, v in a.items():
        print(f"  {run:12s} n={len(v):2d}" + (f" mean {st.mean(v):.2f} sd {st.stdev(v):.2f}" if len(v) > 1 else ""))
    if all(len(v) > 1 for v in a.values()):
        d, lo, hi = welch(a["p6_accepted"], a["record"])
        m = st.mean(a["p6_accepted"])
        print(f"  D = {d:+.2f} [{lo:+.2f}, {hi:+.2f}]; beats the record, replicated: {'YES' if lo > 0 else 'NO'}; "
              f"+1 point: {'YES' if d >= 1 else 'NO'}; with confidence: {'YES' if lo >= 1 else 'NO'}; "
              f"mean {m:.2f} >= 98.17: {'YES' if m >= 98.17 else 'NO'}")
else:
    print("\nP6c not built (nothing accepted).")
