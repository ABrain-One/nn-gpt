"""Read-only look at a pilot generation folder: why jobs produced no code, and what every replacement is
(parameters, ratio, pool ids named in the <reason>, the reason text).
Usage: python3 pilot_inspect.py ~/E13_pilot/generation_r2"""
import csv
import glob
import json
import os
import re
import sys

G = os.path.expanduser(sys.argv[1])
print("== jobs without code")
for d in sorted(glob.glob(os.path.join(G, "*", "failed", "B*"))):
    a = json.load(open(d + "/attempts.json")) if os.path.exists(d + "/attempts.json") else []
    t = json.load(open(d + "/transcript.json")) if os.path.exists(d + "/transcript.json") else []
    nn = [f[9:-3] for f in os.listdir(d) if f.startswith("original_")]
    last = a[-1] if a else {}
    run = d.split(os.sep)[-3]
    print(run, (nn[0] if nn else "?")[:12], "| rounds", len(t), "| finish", [x.get("finish") for x in t],
          "| prompt tokens", [x.get("prompt_tokens") for x in t][:1], "| stage", last.get("stage"), "|",
          str(last.get("error", ""))[:150].replace("\n", " "))
print()
print("== replacements")
for run in sorted(d for d in os.listdir(G) if os.path.exists(os.path.join(G, d, "structure.csv"))):
    p = os.path.join(G, run, "structure.csv")
    if not os.path.exists(p):
        continue
    for r in csv.DictReader(open(p)):
        if r.get("cls") != "replacement":
            continue
        f = os.path.join(G, run, "synth_nn", "B" + r["B"], "full_output.txt")
        txt = open(f).read() if os.path.exists(f) else ""
        m = re.findall(r"<reason>(.*?)</reason>", txt, re.S)
        why = (m[-1] if m else "").strip().replace("\n", " ")
        src = ",".join(sorted(set(re.findall(r"A\d\d", why)))) or "-"
        ratio = float(r["ratio"]) if r.get("ratio") else 0.0
        print("%-5s %-10s params %10s x%7.2f src %-8s | %s" % (run, r["nn"][:10], r.get("params") or "?", ratio, src, why[:160]))
