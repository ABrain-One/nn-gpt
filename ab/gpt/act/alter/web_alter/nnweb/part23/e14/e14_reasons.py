"""What does the LLM say it is doing? Keyword categories in its own <reason> blocks (E14 diagnosis, post hoc).

Usage: python3 e14_reasons.py E13_REASONS_JSONL ARCH_DIR OUT_DIR
  E13_REASONS_JSONL  from e14_reasons_collect.py (E13 generation, one line per model folder)
  ARCH_DIR           extracted E9/E10/E12 archives: first <reason> block of generation/*/synth_nn/B*/full_output.txt
Writes OUT_DIR/reasons_summary.txt: per group, % of reasons that mention each category (a reason can hit several),
and 3 example reasons per group (first 300 characters). Categories are regex on the reason text, case-insensitive.
"""
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

R13, ARCH, OUT = (Path(a).expanduser() for a in sys.argv[1:4])
OUT.mkdir(parents=True, exist_ok=True)
CAT = {
    "names ResNet": r"resnet",
    "proven/standard/well-known": r"proven|well[- ]established|well[- ]known|standard|widely[- ]used|reliable|"
                                  r"classic|state[- ]of[- ]the[- ]art|popular",
    "fast training / few epochs": r"fast|quick|converge|few epochs|1 epoch|one epoch|single epoch|training speed",
    "residual/skip": r"residual|skip|shortcut",
    "normalization": r"batch ?norm|normali[sz]ation|layernorm|groupnorm",
    "activation swap": r"relu|gelu|silu|swish|mish|activation",
    "efficient/depthwise/mobile": r"depthwise|separable|efficient|mobile|inverted|bottleneck",
    "attention/SE": r"attention|squeeze|excitation|\bse\b|transformer",
    "dense/concat/fractal": r"dense|concat|fractal",
    "wider/deeper/capacity": r"wider|deeper|width|depth|capacity|more (channels|layers|filters)",
    "regularization": r"dropout|drop ?path|regulari[sz]",
    "new/novel/combine": r"novel|new architecture|combine|combination|hybrid|fuse|fusion",
    "fix/bug/error": r"fix|bug|error|non-existent|does not exist|crash",
}
RX = {k: re.compile(v, re.I) for k, v in CAT.items()}
RE = re.compile(r"<reason>(.*?)</reason>", re.S | re.I)
groups = defaultdict(list)
for r in (json.loads(x) for x in open(R13)):
    if r["reason"]:
        arm = "force" if r["arm"].startswith("force") else r["arm"]
        groups[f"E13 {arm}"].append(r["reason"])
for pat, lab in (("E9_*/generation/discovery", "E9 edit"), ("E10_*/generation/discovery", "E10 edit"),
                 ("E12_*/generation/own*", "E12 own"), ("E12_*/generation/web*", "E12 web")):
    for f in sorted(ARCH.glob(pat + "/synth_nn/B*/full_output.txt")):
        m = RE.search(f.read_text(errors="replace"))
        if m and m.group(1).strip():
            groups[lab].append(m.group(1).strip())
order = [g for g in ["E9 edit", "E10 edit", "E12 own", "E12 web", "E13 small", "E13 own", "E13 force", "E13 r18"]
         if groups[g]]
L = []
L.append(f"{'category (% of reasons)':28s}" + "".join(f"{g:>11s}" for g in order))
L.append(f"{'n reasons':28s}" + "".join(f"{len(groups[g]):>11d}" for g in order))
for k, rx in RX.items():
    L.append(f"{k:28s}" + "".join(f"{100 * st.mean(int(bool(rx.search(t))) for t in groups[g]):>11.0f}" for g in order))
L.append(f"{'median length (chars)':28s}" + "".join(f"{st.median(len(t) for t in groups[g]):>11.0f}" for g in order))
L.append("\nExamples (first 300 characters, first 3 per group):")
for g in order:
    L.append(f"--- {g}")
    for t in groups[g][:3]:
        L.append("  * " + " ".join(t.split())[:300])
(OUT / "reasons_summary.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
