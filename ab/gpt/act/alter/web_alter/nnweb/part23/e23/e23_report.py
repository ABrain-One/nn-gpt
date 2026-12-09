"""E23 (Plan B) report, descriptive (E23_protocol.md). Standard library only. Run once, after the last round.

Usage: python3 e23_report.py ROOT
Per round and in total: proposals, valid (passed every check, with verified quotes), trained (1-epoch result with
their settings), above the base's mean in the same round, best single accuracy; quotes per valid design and distinct
web domains; the techniques named in the reasons (share of valid designs); the 10 best designs by accuracy with their
technique and cited URLs. These numbers describe the pipeline; there is no hypothesis test.
"""
import ast
import json
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(sys.argv[1]).expanduser()
TECH = {"attention": r"attention", "squeeze-excitation": r"squeeze|excitation|\bse\b", "gating": r"\bgat(e|ed|ing)\b",
        "depthwise / separable": r"depthwise|separable", "multi-branch / inception": r"multi-branch|inception|branch",
        "fractal": r"fractal", "dense connections": r"dense", "normalisation": r"norm", "activation": r"gelu|silu|mish|swish",
        "downsampling / pooling": r"downsampl|pool|stride", "stochastic depth / drop-path": r"drop.?path|stochastic depth"}


def acc(d):
    f = d / "eval_info.json"
    if not f.is_file():
        return None
    p = json.loads(f.read_text())["eval_args"]["prm"]
    p = p if isinstance(p, dict) else ast.literal_eval(p)
    over = json.loads((d / "prm_override.json").read_text())
    return p["accuracy"] * 100 if all(p.get(k) == v for k, v in over.items()) else None


tot = Counter()
best, doms, nq, reasons = [], set(), [], []
print("E23 report (Plan B: web-quoted from-scratch designs)\n")
for rd in sorted((p for p in ROOT.glob("r*") if re.fullmatch(r"r\d+", p.name)), key=lambda p: int(p.name[1:])):
    gen, S = rd / "gen" / "synth_nn", rd / "screen"
    props = list(gen.glob("B*"))
    valid = [d for d in props if (d / "new_nn.py").is_file()]
    base = [a for a in (acc(d) for d in (S / "record" / "synth_nn").glob("B*")) if a is not None]
    bm = st.mean(base) if base else None
    trained = []
    for d in (S / "web" / "synth_nn").glob("B*"):
        a = acc(d)
        if a is None:
            continue
        src = Path(json.loads([l for l in (S / "web" / "results.jsonl").read_text().splitlines()
                               if json.loads(l)["B"] == int(d.name[1:])][0])["source"])
        trained.append(a)
        ev = json.loads((src / "evidence.json").read_text()) if (src / "evidence.json").is_file() else []
        r = re.findall(r"<reason>(.*?)</reason>", (src / "full_output.txt").read_text(errors="replace"), re.S)
        best.append((a, rd.name, src.name, (r[-1] if r else "")[:160].replace("\n", " "), sorted({e["url"] for e in ev})))
    for d in valid:
        ev = json.loads((d / "evidence.json").read_text()) if (d / "evidence.json").is_file() else []
        nq.append(len(ev))
        doms |= {urlparse(e["url"]).netloc for e in ev}
        r = re.findall(r"<reason>(.*?)</reason>", (d / "full_output.txt").read_text(errors="replace"), re.S)
        reasons.append(r[-1].lower() if r else "")
    above = sum(a > bm for a in trained) if bm is not None else 0
    tot.update(proposals=len(props), valid=len(valid), trained=len(trained), above=above)
    print(f"  {rd.name}: proposals {len(props)}, valid {len(valid)}, trained {len(trained)}, above the base "
          f"({bm:.2f}) {above}" + (f", best {max(trained):.2f}" if trained else "") if bm is not None else f"  {rd.name}: no base result")
print(f"\nTotal: proposals {tot['proposals']}, valid {tot['valid']}, trained {tot['trained']}, above the base {tot['above']}")
print(f"Quotes per valid design: mean {st.mean(nq) if nq else 0:.1f}; distinct web domains {len(doms)}")
print("Techniques named in the reasons (share of valid designs): " + ", ".join(
    f"{k} {100 * sum(bool(re.search(p, x)) for x in reasons) / max(1, len(reasons)):.0f}%" for k, p in TECH.items()))
print("\nTop 10 by one-epoch accuracy (single training):")
for a, rn, b, r, urls in sorted(best, reverse=True)[:10]:
    print(f"  {a:6.2f} {rn} {b}: {r} | {', '.join(urls[:3])}")
