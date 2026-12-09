"""E21 report (analysis fixed in E21_protocol.md). Standard library only. Run once, after every verification session.

Usage: python3 e21_report.py ROOT VERIFY_DIR [VERIFY_DIR ...]
50-epoch verification (each VERIFY_DIR one machine; runs record, web_final, noweb_final): per training the best test
accuracy over the epochs of its history (training_summary.json) and the epoch-1 accuracy; trainings with fewer than 50
epochs or without a history are listed and excluded. Pooled over the sessions (and per session), Welch 95% (t table):
  PRIMARY 1: web_final - record      -> "the web-informed configuration beats the record after 50 epochs" if CI > 0;
             Dr. Ignatov's goal: "+1 point" if the difference >= 1.00, "+1 point with confidence" if the CI lower
             bound >= 1.00
  PRIMARY 2: web_final - noweb_final -> "web evidence leads to a better configuration" if CI > 0
  also:      noweb_final - record; the same three differences for the epoch-1 accuracy.
Screening (ROOT/r1, r2): per arm proposals valid / trained, distinct backbones, mean predicted best and epoch-2
accuracy, Welch of web - noweb over trained proposals (predicted best); provenance: share of web proposals that cite a
fact about one of their two backbones; backbones each arm chose; the finals' configurations and evidence.
"""
import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).expanduser()
VDIRS = [Path(a).expanduser() for a in sys.argv[2:]]
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042, 60: 2.000, 120: 1.980}


def tq(df):
    return [v for k, v in sorted(T95.items()) if df >= k][-1] if df >= 1 else T95[1]


def welch(a, b):
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan"), float("nan")
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1
    d = st.mean(a) - st.mean(b)
    return d, d - tq(df) * se, d + tq(df) * se


def history(d):
    f = d / "training_summary.json"
    if not f.is_file():
        return None
    ep = {e["epoch"]: e["test_accuracy"] * 100 for e in json.loads(f.read_text())["epoch_details"]}
    return ep


print("E21 report\n\n1. 50-epoch verification")
best = {r: [] for r in ("record", "web_final", "noweb_final")}
first = {r: [] for r in best}
per = []
for V in VDIRS:
    sb, sf = {r: [] for r in best}, {r: [] for r in best}
    for run in (V / "run_order.txt").read_text().split():
        for d in sorted((V / run / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
            ep = history(d)
            if not ep or len(ep) < 50:
                print(f"  excluded {V.name}/{run}/{d.name}: {'no history' if not ep else f'{len(ep)} epochs'}")
                continue
            sb[run].append(max(ep.values()))
            sf[run].append(ep[1])
    for r in best:
        best[r] += sb[r]
        first[r] += sf[r]
    per.append((V.name, sb))
for name, sb in per + [("pooled", best)]:
    print(f"  {name}: " + ", ".join(f"{r} n {len(v)} mean {st.mean(v):.2f} sd {st.stdev(v) if len(v) > 1 else 0:.2f}"
                                     for r, v in sb.items() if v))
d, lo, hi = welch(best["web_final"], best["record"])
print(f"\n  PRIMARY 1: web_final - record (best within 50 epochs) {d:+.2f} [{lo:+.2f}, {hi:+.2f}] -> "
      + ("the web-informed configuration beats the record after 50 epochs" if lo > 0 else "not shown")
      + ("; +1 point with confidence" if lo >= 1 else "; +1 point" if d >= 1 else ""))
d, lo, hi = welch(best["web_final"], best["noweb_final"])
print(f"  PRIMARY 2: web_final - noweb_final {d:+.2f} [{lo:+.2f}, {hi:+.2f}] -> "
      + ("web evidence leads to a better configuration" if lo > 0 else "not shown"))
d, lo, hi = welch(best["noweb_final"], best["record"])
print(f"  noweb_final - record {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
print("  epoch 1: " + "; ".join(f"{a} - {b} {welch(first[a], first[b])[0]:+.2f} [{welch(first[a], first[b])[1]:+.2f}, "
                                f"{welch(first[a], first[b])[2]:+.2f}]" for a, b in (("web_final", "record"),
                                ("web_final", "noweb_final"), ("noweb_final", "record"))))
for name, sb in per:
    print(f"  {name}: web_final - record {welch(sb['web_final'], sb['record'])[0]:+.2f}, web_final - noweb_final "
          f"{welch(sb['web_final'], sb['noweb_final'])[0]:+.2f}")

print("\n2. Screening and provenance")
ev = {}
evf = ROOT / "evidence.json"
if evf.is_file():
    ev = {f["id"]: f for f in json.loads(evf.read_text())}
arm_pred = {"web": [], "noweb": []}
for arm in ("web", "noweb"):
    valid = trained = cites_own = 0
    bbs = {}
    for rnd in (1, 2):
        g = ROOT / f"r{rnd}" / f"gen_{arm}"
        for d in sorted((g / "synth_nn").glob("B*")):
            if not (d / "cfg.json").is_file():
                continue
            valid += 1
            c = json.loads((d / "cfg.json").read_text())
            for b in (c["backbone_a"], c["backbone_b"]):
                bbs[b] = bbs.get(b, 0) + 1
            if arm == "web" and any(ev.get(i, {}).get("backbone") in (c["backbone_a"], c["backbone_b"])
                                    for i in c.get("evidence", [])):
                cites_own += 1
        pf = ROOT / f"r{rnd}" / "pred.csv"
        if pf.is_file():
            for r in csv.DictReader(open(pf)):
                if r["run"] == arm and r["pred"] not in ("", None):
                    trained += 1
                    arm_pred[arm].append(float(r["pred"]))
    print(f"  {arm}: valid {valid}, trained {trained}, distinct backbones {len(bbs)}, mean predicted "
          f"{st.mean(arm_pred[arm]) if arm_pred[arm] else float('nan'):.2f}"
          + (f", proposals citing a fact about one of their backbones {cites_own}/{valid}" if arm == "web" else ""))
    print("    backbones: " + ", ".join(f"{b} {n}" for b, n in sorted(bbs.items(), key=lambda kv: -kv[1])))
d, lo, hi = welch(arm_pred["web"], arm_pred["noweb"])
print(f"  predicted best, web - noweb over trained proposals: {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
fin = ROOT / "finals.json"
if fin.is_file():
    for arm, f in json.loads(fin.read_text())["finals"].items():
        if not f:
            print(f"  final {arm}: none")
            continue
        c = json.loads((Path(f["source"]) / "cfg.json").read_text())
        print(f"  final {arm}: {c['backbone_a']} + {c['backbone_b']}, {c['optimizer']} lr {c['lr']} wd {c['weight_decay']}; "
              f"mean predicted {f['mean_pred']:.2f} over {f['n']}; evidence {c.get('evidence')}")
        for i in c.get("evidence", []):
            if i in ev:
                print(f"     [{i}] {ev[i]['backbone']}: \"{ev[i]['quote'][:160]}\" {ev[i]['url']}")
