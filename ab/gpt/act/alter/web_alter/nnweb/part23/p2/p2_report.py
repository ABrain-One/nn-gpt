"""P2 report (protocol P2_protocol.md), printed once at the end of the run.
Usage: python3 p2_report.py ROOT
Verification (g1/verify): record, cand_1, cand_2, 10 trainings each; the acceptance (e18_decide.py) as recorded.
Confirmation (P2c, if built): D = mean(p2_accepted) - mean(record), Welch 95% CI (t table as e18_decide.py).
Primary: beats the record, replicated, if the CI lower bound > 0. Dr. Ignatov's goal: "+1 point" if D >= 1.00;
"+1 point with confidence" if the lower bound >= 1.00; also against the published value (mean >= 98.17 = 97.17 + 1).
Trainings that did not run with their settings are excluded and listed. Parameters of each run from the CPU count in
the generation's attempts (if present)."""
import ast
import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).expanduser()
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}


def prm_of(f):
    p = json.loads(f.read_text())["eval_args"]["prm"]
    return p if isinstance(p, dict) else ast.literal_eval(p)


def runs(v):
    out, exc = {}, []
    for run in (v / "run_order.txt").read_text().split():
        vals = []
        for d in sorted((v / run / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
            f = d / "eval_info.json"
            if f.is_file():
                p, over = prm_of(f), json.loads((d / "prm_override.json").read_text())
                if all(p.get(k) == x for k, x in over.items()):
                    vals.append(p["accuracy"] * 100)
                else:
                    exc.append(f"{run}/{d.name}")
        out[run] = vals
    return out, exc


def welch(a, b):
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1
    d = st.mean(a) - st.mean(b)
    t = T95[max(1, min(20, int(df)))]
    return d, d - t * se, d + t * se


def show(title, acc):
    print(title)
    for r, v in acc.items():
        if v:
            sd = st.stdev(v) if len(v) > 1 else float("nan")
            print(f"  {r:12s} n={len(v):2d} mean {st.mean(v):.2f} sd {sd:.2f} min {min(v):.2f} max {max(v):.2f}")
        else:
            print(f"  {r:12s} n= 0")


E = ROOT / "g1"
print("P2 report (pretrained designer, training fixed to the record's; 1 epoch, CIFAR-10)\n")
for r in (1, 2, 3, 4):
    s = E / "screen" / f"r{r}"
    print(f"round {r}: {len(list(s.glob('s3/synth_nn/B*/eval_info.json')))} designs screened, "
          f"{len(list(s.glob('**/error.txt')))} training errors")
sel = json.loads((E / "selection.json").read_text())
print("selection:", json.dumps(sel["selected"]))
acc, exc = runs(E / "verify")
show("\nVerification (one session):", acc)
dec = json.loads((E / "decision.json").read_text())
print(f"  decision (e18_decide.py): {'ACCEPTED' if dec['accepted'] else 'NOT ACCEPTED'}; best {dec.get('best')}, "
      f"D {dec.get('D', float('nan')):+.2f} [{dec.get('lo', float('nan')):+.2f}, {dec.get('hi', float('nan')):+.2f}]")
if exc:
    print("  excluded (not run with their settings):", exc)
C = ROOT / "P2c"
if not C.exists():
    print("\nP2c not built (nothing accepted). The record is not improved by P2.")
    sys.exit(0)
acc, exc = runs(C)
show("\nP2c confirmation (fresh session):", acc)
if len(acc["record"]) > 1 and len(acc["p2_accepted"]) > 1:
    d, lo, hi = welch(acc["p2_accepted"], acc["record"])
    m = st.mean(acc["p2_accepted"])
    print(f"  D = p2_accepted - record = {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    print(f"  primary (beats the record, replicated): {'YES' if lo > 0 else 'NO'}")
    print(f"  +1 point (D >= 1.00): {'YES' if d >= 1.0 else 'NO'}; with confidence (lower >= 1.00): "
          f"{'YES' if lo >= 1.0 else 'NO'}")
    print(f"  against the published 97.17: mean {m:.2f}, >= 98.17: {'YES' if m >= 98.17 else 'NO'}")
if exc:
    print("  excluded (not run with their settings):", exc)
