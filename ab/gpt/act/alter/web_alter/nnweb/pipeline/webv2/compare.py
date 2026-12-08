"""Side-by-side view of web v2 pilot runs (suggestion quality only, no accuracy).

  python -m ab.gpt.util.knowledge.webv2.compare RUN_DIR [RUN_DIR ...] [--blind OUT.csv]

Prints, per network, the kept items of every run (block -> class, source, forward check) and the drop reasons.
--blind writes all kept items of all runs, shuffled with a fixed seed and WITHOUT the run name, URL or quote, for
rating without knowing which condition produced an item; the key (row id -> run) goes to OUT.key.csv.
Rating scale for the blind file (column `rating`):
  U  useful: a real block the network does not have, plausible for this architecture on 32x32 CIFAR-10
  G  generic: a real but basic layer (norm, pooling, dropout, activation) or an outdated one (LRN)
  M  misfit: does not fit this architecture (e.g. BatchNorm2d on transformer tokens) or the class does not match the block
"""
import argparse
import csv
import json
import random
from pathlib import Path

GENERIC = {"BatchNorm1d", "BatchNorm2d", "LayerNorm", "GroupNorm", "InstanceNorm2d", "LocalResponseNorm", "Dropout",
           "Dropout2d", "MaxPool2d", "AvgPool2d", "AdaptiveAvgPool2d", "AdaptiveMaxPool2d", "ReLU", "ReLU6", "GELU",
           "SiLU", "Hardswish", "Mish", "LeakyReLU", "ELU", "PReLU", "Linear", "Conv2d", "Upsample", "Softmax", "Sigmoid"}


def load(run):
    run = Path(run).expanduser()
    return run.name, {r["nn"]: r for r in map(json.loads, open(run / "details.jsonl"))}


def kept(rec):
    return [it for it in rec["items"] if it.get("decision") == "kept"]


def short(it):
    chk = it.get("check", {})
    src = "nn" if chk.get("source") == "torch.nn" else ("rag+fwd" if chk.get("forward_ok") else "rag")
    return f"{it['block']} -> {it['cls']} [{src}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--blind", default=None)
    a = ap.parse_args()
    runs = [load(r) for r in a.runs]
    nets = sorted(set().union(*(recs.keys() for _, recs in runs)))
    for nn in nets:
        print(f"\n=== {nn}")
        for name, recs in runs:
            rec = recs.get(nn)
            if rec is None:
                print(f"  {name:10s} (not in run)")
                continue
            k = kept(rec)
            drops = [f"{it['block']} ({it.get('decision', '?').replace('dropped: ', '')[:40]})"
                     for it in rec["items"] if it.get("decision") != "kept"]
            pages = f"pages {len(rec.get('pages_kept', []))} | " if "pages_kept" in rec else ""
            print(f"  {name:10s} {pages}kept {len(k)}: " + ("; ".join(short(it) for it in k) or "-"))
            if drops:
                print(f"  {'':10s} dropped: " + "; ".join(drops))
            if not rec["items"] and rec.get("answer"):
                print(f"  {'':10s} raw answer (no items): {rec['answer'][:300]!r}")
    print("\n=== summary (kept items)")
    print(f"  {'run':10s} {'networks':>8s} {'items':>6s} {'generic':>8s} {'specific':>8s} {'rag fwd ok':>10s}")
    for name, recs in runs:
        ks = [it for r in recs.values() for it in kept(r)]
        gen = sum(it["cls"].replace("nn.", "") in GENERIC for it in ks)
        fwd = sum(bool(it.get("check", {}).get("forward_ok")) for it in ks)
        print(f"  {name:10s} {sum(bool(kept(r)) for r in recs.values()):8d} {len(ks):6d} {gen:8d} {len(ks) - gen:8d} {fwd:10d}")
    if len(runs) >= 2:
        (n1, r1), (n2, r2) = runs[0], runs[1]
        same = sum(sorted(i["block"] for i in r1[n]["items"]) == sorted(i["block"] for i in r2[n]["items"])
                   for n in nets if n in r1 and n in r2)
        print(f"\n  identical proposed item lists {n1} vs {n2}: {same}/{len(nets)} networks")
    if a.blind:
        rows = [dict(nn=nn, block=it["block"], why=it.get("why", ""), cls=it["cls"], run=name)
                for name, recs in runs for nn, r in recs.items() for it in kept(r)]
        random.Random(0).shuffle(rows)
        out = Path(a.blind).expanduser()
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "nn", "block", "why", "class", "rating"])
            for i, r in enumerate(rows, 1):
                w.writerow([i, r["nn"], r["block"], r["why"], r["cls"], ""])
        with open(out.with_suffix(".key.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "run"])
            w.writerows((i, r["run"]) for i, r in enumerate(rows, 1))
        print(f"\n  blind rating file: {out} ({len(rows)} items) | key: {out.with_suffix('.key.csv')}")


if __name__ == "__main__":
    main()
