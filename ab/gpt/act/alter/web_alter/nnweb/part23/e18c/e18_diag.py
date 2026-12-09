"""E18 design diagnosis WITHOUT accuracies (reads generation folders only: new_nn.py, attempts.json, full_output.txt;
never eval_info.json or screen/verify results).

Usage (on .56, venv with numpy): python3 e18_diag.py BASE.py GEN_ROOT_LABEL=DIR [...]
  DIR = a folder that contains gen/r*_s3/synth_nn/B*/ (E17 root, or an E18 generation g1, g2, ...)
Per folder: proposals with code, passed the checks (last smoke ok), failure reasons (grouped), parameters of passed
designs, MinHash similarity of passed designs to BASE (how far they move from the model to improve), building blocks
used (share of passed designs), and frequent words in the LLM's <reason> blocks.
"""
import json
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path.home() / "e15"))
import e15_mh as mh  # noqa: E402

BASE = Path(sys.argv[1]).expanduser().read_text()
BSIG = mh.signature(BASE)
BLOCKS = {
    "depthwise conv (groups=)": r"groups\s*=",
    "sigmoid gate": r"sigmoid",
    "squeeze-excitation (pool + fc/conv + sigmoid)": r"(AdaptiveAvgPool2d|adaptive_avg_pool2d)[\s\S]{0,400}sigmoid",
    "attention (MultiheadAttention / softmax / einsum)": r"MultiheadAttention|softmax|einsum",
    "GELU": r"GELU|gelu\(",
    "SiLU / Swish": r"SiLU|silu\(|Hardswish",
    "drop-path / stochastic depth": r"DropPath|drop_path|stochastic",
    "fractal join (stack().mean)": r"stack\([^)]*\)\s*\.mean\(|Fractal",
    "max pooling": r"MaxPool2d|max_pool2d",
    "BatchNorm": r"BatchNorm2d",
    "LayerNorm / GroupNorm": r"LayerNorm|GroupNorm",
    "residual add": r"\+\s*(identity|shortcut|residual|skip|x)\b|\+=",
    "multi-branch concat (torch.cat)": r"torch\.cat\(",
}
STOP = set("the a an and or of to in for with from is are be by that this as on it its which into than more model "
           "models block blocks design layer layers each use uses using while also our we will can should".split())


def last_smoke(d):
    try:
        sm = [a for a in json.loads((d / "attempts.json").read_text()) if a.get("stage") == "smoke"]
    except (OSError, ValueError):
        return None
    return sm[-1] if sm else None


def reason_of(d):
    f = d / "full_output.txt"
    if not f.is_file():
        return ""
    r = re.findall(r"<reason>(.*?)</reason>", f.read_text(errors="replace"), re.S | re.I)
    return r[-1] if r else ""


def group(err):
    e = (err or "").lower()
    for key, pat in [("too similar", "too similar"), ("size limit", "parameters; the limit"),
                     ("protected training functions changed", "protected|must stay|unchanged|character"),
                     ("shape / channel error", "size mismatch|shape|channels|expected input"),
                     ("device error", "device"), ("not used param", "is not used"),
                     ("resnet default", "resnet-style"), ("one-pass check", "one pass"),
                     ("other runtime error", "error|exception")]:
        if re.search(pat, e):
            return key
    return "other" if e else "no smoke record"


for arg in sys.argv[2:]:
    label, root = arg.split("=", 1)
    dirs = sorted(Path(root).expanduser().glob("gen/r*_s3/synth_nn/B*"))
    code = [d for d in dirs if (d / "new_nn.py").is_file()]
    passed, fails, params, sims, reasons = [], Counter(), [], [], Counter()
    blocks = Counter()
    for d in code:
        s = last_smoke(d)
        if s and s.get("ok"):
            passed.append(d)
            src = (d / "new_nn.py").read_text(errors="replace")
            if s.get("params"):
                params.append(s["params"])
            sims.append(float(mh.similarity(mh.signature(src), BSIG[None, :])[0]))
            for b, pat in BLOCKS.items():
                blocks[b] += bool(re.search(pat, src))
            words = [w for w in re.findall(r"[a-z][a-z\-]{3,}", reason_of(d).lower()) if w not in STOP]
            reasons.update(set(words))
        else:
            fails[group(s.get("error") if s else None)] += 1
    n = len(passed)
    print(f"\n=== {label}: {len(code)} proposals with code, {n} passed ({100 * n / max(1, len(code)):.0f}%)")
    print("  failures: " + ", ".join(f"{k} {v}" for k, v in fails.most_common()))
    if n:
        print(f"  params of passed: median {st.median(params) / 1e6:.2f}M, range {min(params) / 1e6:.2f}-"
              f"{max(params) / 1e6:.2f}M" if params else "  params: -")
        q = sorted(sims)
        print(f"  similarity to the base: median {st.median(q):.2f}, max {q[-1]:.2f}, "
              f">= 0.5: {sum(x >= 0.5 for x in q)}, >= 0.7: {sum(x >= 0.7 for x in q)} of {n}")
        print("  blocks (share of passed): " + "; ".join(f"{b} {100 * c / n:.0f}%" for b, c in blocks.most_common()))
        print("  reason words (share of passed): " + ", ".join(f"{w} {100 * c / n:.0f}%" for w, c in
                                                              reasons.most_common(15)))
