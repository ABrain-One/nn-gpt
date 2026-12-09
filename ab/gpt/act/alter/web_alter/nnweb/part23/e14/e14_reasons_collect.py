"""Collect the LLM's own explanations from E13 generation (read-only; system python3, no dependencies).

Usage (on .57): python3 ~/e13/e14_reasons_collect.py ~/E13_qwen38_replace-and-verify_web-forced-vs-own_27nets ~/E13_export/e13_reasons.jsonl
For every generated model folder generation/<arm>/synth_nn/B*: the text of the first <reason>...</reason> block in its
LLM output files (full_output.txt, transcript.json, attempts.json, *.txt; first that has one), else "" with the list of
files present. One JSON line per folder: arm, B, network, source_file, reason.
"""
import json
import re
import sys
from pathlib import Path

E, OUT = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
RE = re.compile(r"<reason>(.*?)</reason>", re.S | re.I)
short = lambda n: n.split("-")[0] if n.count("-") >= 4 else n  # noqa: E731
n = found = 0
with open(OUT, "w") as out:
    for arm in ["force1", "force2", "force3", "own", "small", "r18"]:
        run = E / "generation" / arm
        nets = {}
        rj = run / "results.jsonl"
        if rj.is_file():
            for line in rj.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    nets[str(r["B"])] = short(r["nn"])
        for d in sorted((run / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
            files = [d / "full_output.txt", d / "transcript.json", d / "attempts.json"] + sorted(d.glob("*.txt"))
            reason, src = "", ""
            for f in files:
                if f.is_file():
                    m = RE.search(f.read_text(errors="replace"))
                    if m:
                        reason, src = m.group(1).strip(), f.name
                        break
            n += 1
            found += bool(reason)
            out.write(json.dumps({"arm": arm, "B": int(d.name[1:]), "network": nets.get(d.name[1:], "?"),
                                  "source_file": src or ",".join(sorted(p.name for p in d.iterdir()))[:200],
                                  "reason": reason}) + "\n")
print(f"{n} folders, {found} with a <reason> block -> {OUT}")
