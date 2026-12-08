"""E13 main: forced web architectures and the ResNet-18 note (rules fixed 11 Nov, before any E13 main job).

From the pool (built with fixed queries that name no network, so nothing in it depends on the 27 networks), keep
entries that (1) come from a primary source (code repository, model hub, paper, or project/documentation page; host
github.com, *.github.io, huggingface.co, arxiv.org, openreview.net, paperswithcode.com, thecvf.com, *.readthedocs.io or
docs.*), (2) report a CIFAR-10 result of at least MIN percent (largest percentage in "result"; "x% error" counts as
100 - x), (3) have a name not seen before (normalized). The best K by reported result are the forced architectures:
OUT/f<k>.json = {nn: note}, the same note for every network. OUT/r18.json = the CIFAR ResNet-18 layout of E8 as note.
OUT/ranked.json lists the chosen entries, OUT/rejected.json every other entry with its reason.
Usage: python e13_rank_main.py POOL_JSON SET_CSV OUT [K=4] [MIN=85]"""
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

pool = json.load(open(Path(sys.argv[1]).expanduser()))
nets = pd.read_csv(Path(sys.argv[2]).expanduser())["nn"].tolist()
out = Path(sys.argv[3]).expanduser()
K = int(sys.argv[4]) if len(sys.argv) > 4 else 4
MIN = float(sys.argv[5]) if len(sys.argv) > 5 else 85.0
if out.exists():
    sys.exit(f"{out} exists")
out.mkdir(parents=True)
PRIMARY = re.compile(r"(^|\.)(github\.com|githubusercontent\.com|huggingface\.co|arxiv\.org|openreview\.net|"
                     r"paperswithcode\.com|thecvf\.com|readthedocs\.io)$|\.github\.io$|^docs\.")
R18 = ("[R18] CIFAR ResNet-18 (the standard layout, as forced in E8)\n  Layout: a 3x3 stem convolution with 64 channels, "
       "stride 1, BatchNorm and ReLU, no max-pooling; four stages of two BasicBlocks with widths 64, 128, 256 and 512; "
       "stride 2 in the first block of stages 2 to 4; a 1x1 convolution with BatchNorm as shortcut where stride or width "
       "change; all convolutions without bias; global average pooling and a linear layer.")


def score(res):
    vals = []
    for m in re.finditer(r"(\d{1,3}(?:\.\d+)?)\s*%(\s*(?:top-1\s*)?error)?", str(res or "").lower()):
        v = float(m.group(1))
        if v <= 100:
            vals.append(100 - v if m.group(2) else v)
    return max(vals) if vals else None


def key(name):
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


ranked, rejected, seen = [], [], set()
for e in sorted(pool, key=lambda e: (-(score(e.get("result")) or -1), e["id"])):
    host = (urlparse(e["url"]).hostname or "").lower()
    sc = score(e.get("result"))
    why = ("not a primary source" if not PRIMARY.search(host) else "no reported CIFAR-10 result" if sc is None
           else f"reported result below {MIN:g}%" if sc < MIN else "name already chosen" if key(e["name"]) in seen
           else "beyond the best K" if len(ranked) >= K else "")
    if why:
        rejected.append(dict(id=e["id"], name=e["name"], url=e["url"], reported=sc, reason=why))
        continue
    seen.add(key(e["name"]))
    ranked.append(dict(e, reported=sc))
(out / "ranked.json").write_text(json.dumps(ranked, indent=1))
(out / "rejected.json").write_text(json.dumps(rejected, indent=1))
for k, e in enumerate(ranked, 1):
    note = (f"[{e['id']}] {e['name']} (source: {e['url']}; reported on CIFAR-10: {e['result']})\n"
            f"  Layout: {e['layout']}\n  Quote: \"{e['quote']}\"")
    (out / f"f{k}.json").write_text(json.dumps({nn: note for nn in nets}, indent=1))
    print(f"f{k}: {e['id']} {e['name']} ({e['reported']:.2f}) {e['url']}")
(out / "r18.json").write_text(json.dumps({nn: R18 for nn in nets}, indent=1))
print(f"{len(ranked)} forced architectures, {len(rejected)} entries rejected; r18 note for {len(nets)} networks")
if not ranked:
    sys.exit("no architecture passes the rules")
