"""Novelty figure for one E13 candidate: the web description it was forced to implement, next to its new code lines,
each line coloured by where it exists (from e13_novelty.py), and tagged with the element of the web description it
implements.

Usage: python make_fig_novelty.py E13_EXPORT_DIR NETWORK ARM WEBKEY   e.g.  ~/E13_export FractalNet force f3
Colours: grey = the identical line exists in at least one NN Dataset network; red = not found in any of the NN
Dataset's networks. Web tags (right margin) are assigned by keyword rules written below, from the description's own
words; they show which description element a line implements, not that the line was copied.
Writes E13_EXPORT_DIR/figures/novelty_<network>_<arm>.{pdf,png}.
"""
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

X, NET, ARM, KEY = Path(sys.argv[1]).expanduser(), sys.argv[2], sys.argv[3], sys.argv[4]
web = json.loads((X / "inputs" / "rank" / f"{KEY}.json").read_text())
desc = next(v for k, v in web.items() if k.split("-")[0] == NET)
txt = (X / "novelty" / f"{NET}_{ARM}.txt").read_text().splitlines()
head, lines = txt[0], [l for l in txt[2:] if l.strip()]
RES = (("shortcut", "out +=", "ResidualBlock(", "class ResidualBlock", "class BasicBlock"), "residual block")
TAGS_BY_SOURCE = {  # only elements the source description itself names
    "f1": [RES],  # ResNet-9: "uses residual blocks"
    "f2": [RES],
    "f3": [  # Final Model: "4 convolution stages (up to 256 channels) - Batch normalization after convolution blocks -
             # Residual-style skip connection in deeper feature stages"
        (RES[0], "residual skip connection"),
        (("BatchNorm",), "batch norm after conv"),
        (("block1", "block2", "block3", "block4", ", 64,", "(64, 128", "(128, 256", "(256, 256"), "4 stages, up to 256 ch."),
    ],
}
TAGS = TAGS_BY_SOURCE.get(KEY, [RES])


def tag(code):
    if "isinstance" in code or code.startswith("nn.init"):
        return ""  # weight initialisation, not part of the described layout
    for keys, t in TAGS:
        if any(k in code for k in keys):
            return t
    return ""


rows = []
for l in lines:
    lab, rest = l[:4].strip(), l[5:]
    code = rest.split("    [e.g.")[0]
    rows.append((lab, code, tag(code)))

h = 0.32 * len(rows) + 1.6
fig = plt.figure(figsize=(15, h))
axl = fig.add_axes([0.01, 0.02, 0.25, 0.92]); axl.axis("off")
axr = fig.add_axes([0.28, 0.02, 0.71, 0.92]); axr.axis("off")
axl.set_title("web source given to the LLM (verbatim)", fontsize=10, loc="left")
axl.text(0, 1, "\n".join(textwrap.fill(p, 48) for p in desc.split("\n")), va="top", fontsize=8, family="DejaVu Sans")
axr.set_title(f"{NET}, {ARM} candidate: architecture lines not in its original "
              f"(grey: exists in the NN Dataset, red: in none of its networks)", fontsize=10, loc="left")
n = len(rows)
for i, (lab, code, t) in enumerate(rows):
    y = 1 - (i + 1) / (n + 1)
    col = "#f4cccc" if lab == "NEW" else "#e8e8e8"
    axr.add_patch(Rectangle((0, y - 0.45 / (n + 1)), 0.80, 0.9 / (n + 1), color=col, lw=0, transform=axr.transAxes))
    axr.text(0.005, y, code[:105], va="center", fontsize=7.2, family="DejaVu Sans Mono", transform=axr.transAxes)
    if t:
        axr.text(0.81, y, "← web: " + t, va="center", fontsize=7.2, color="#1e8449", transform=axr.transAxes)
fig.text(0.28, 0.0, head, fontsize=7.5, color="#444")
(X / "figures").mkdir(exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(X / "figures" / f"novelty_{NET}_{ARM}.{ext}", dpi=180, bbox_inches="tight")
print(head)
