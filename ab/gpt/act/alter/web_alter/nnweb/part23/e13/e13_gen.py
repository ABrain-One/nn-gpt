"""E13 generation. --arm own|web: the replace prompt below (whole file, no few-shot edits); --arm small: the E10
prompt of edit_fewshot.py unchanged (control). Everything else is edit_fewshot.py (smoke test on 2 real batches, up to
2 repairs, protected functions checked). Web notes come in with --extra_info (e13_notes.py). Run from ~/nn-gpt-exp5
with PYTHONPATH=~/nn-gpt-exp5; all other arguments as edit_fewshot.py (use --target_epochs 1, --max_new_tokens 8192).
Usage: python e13_gen.py --arm own|web|small [edit_fewshot arguments]"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from ab.gpt.util.knowledge.exp5 import edit_fewshot as ef

CAP_MIN = 1_000_000
BUILD = r"""
import importlib.util, json, sys
import pandas as pd, torch
f, df = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("m", f); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
prm = {}
try:
    prm = dict(pd.read_pickle(df).get("prm") or {})
except Exception:
    pass
prm.setdefault("lr", 0.01); prm.setdefault("momentum", 0.9); prm.setdefault("dropout", 0.0)
net = m.Net((1, 3, 32, 32), (10,), prm, torch.device("cpu"))
print("PARAMS " + json.dumps(sum(p.numel() for p in net.parameters())))
"""
_ORIG = {}


def count_params(code, row):
    """Parameters of Net((1,3,32,32),(10,),prm,cpu) for this code (as count_params.py), or None."""
    with tempfile.TemporaryDirectory() as d:
        f, df = Path(d) / "m.py", Path(d) / "dataframe.df"
        f.write_text(code)
        row.to_pickle(df)
        try:
            r = subprocess.run([sys.executable, "-c", BUILD, str(f), str(df)], capture_output=True, text=True,
                               timeout=180, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), cwd=d)
        except subprocess.TimeoutExpired:
            return None
    line = next((l for l in r.stdout.splitlines() if l.startswith("PARAMS ")), None)
    return json.loads(line[7:]) if line else None


def cap_of(row):
    nn = row["nn"]
    if nn not in _ORIG:
        _ORIG[nn] = count_params(row["nn_code"], row)
    o = _ORIG[nn]
    return max(o, CAP_MIN) if o else CAP_MIN


_smoke = ef.smoke


def smoke_with_cap(code, row, workdir, timeout):
    """The normal smoke test; if it passes, the parameter limit is checked and a model above it fails like a code error
    (so the repair rounds ask the LLM to make it smaller)."""
    res = _smoke(code, row, workdir, timeout)
    if not res.get("ok"):
        return res
    n, cap = count_params(code, row), cap_of(row)
    res = dict(res, params=n, cap=cap)
    if n is not None and n > cap:
        return dict(res, ok=False, infra=False,
                    error=(f"The model has {n:,} parameters; the limit for this network is {cap:,} parameters. "
                           f"Make the architecture smaller (fewer channels, blocks or layers) so that it stays within "
                           f"the limit; do not return a standard ResNet-18."))
    return res

REPLACE_SYSTEM = """You are a deep-learning researcher who designs image classifiers. You are given one model for \
CIFAR-10 image classification and its measured accuracy after 1 epoch. Produce a much better model. You may, and \
should, replace the whole architecture with a better one or redesign it substantially; small tweaks such as changing \
one activation or adding one normalization layer are not enough. This is research: many attempts fail and that is \
acceptable; what matters is that some attempts are excellent. The model is trained from scratch for exactly @EPOCHS@ \
epoch(s) here, and the best models will later be trained for 50 epochs, so choose an architecture that learns fast and \
also keeps improving with longer training.

Return the complete new file in a single <nn> block.

Rules: keep class Net with the same constructor signature, and keep supported_hyperparameters, train_setup and learn \
exactly as they are, character for character. Hyperparameters and the input pipeline are fixed; use only names the \
file already reads from prm. LEMUR rejects a model that does not use every hyperparameter named in \
supported_hyperparameters: each of those names (for example dropout or momentum) must still be read from prm and \
actually used in the new model, e.g. a dropout layer with p=prm['dropout']. Use only PyTorch and torchvision, no pretrained weights. Define or import every name you \
use. Never hard-code the input resolution; derive what you need from in_shape.

After the code give one short <reason> block: which architecture you chose, where the idea comes from, and why it \
should beat the baseline. Begin your answer with <nn> and write no prose before it."""

REPLACE_USER = """Baseline model, accuracy @ACC@ (LEMUR, after 1 epoch of training).

<nn>
@CODE@
</nn>
@EXAMPLES@@KNOW@
Return the complete file of a much better model."""

REPLACE_REPAIR = """The model below (your new version) fails when it is built and trained on 2 batches:

<nn>
@CODE@
</nn>

Error: @ERR@
@WHERE@
Fix the CAUSE of the error. Return either <edit> blocks against THIS file, exactly as shown, or the complete fixed \
file in a single <nn> block, whichever is shorter. Never delete or weaken error checks and never disable parts of the \
model. Keep supported_hyperparameters, train_setup and learn unchanged, and keep using every hyperparameter named in \
supported_hyperparameters (for example a dropout layer with p=prm['dropout'])."""

FORCE_SYSTEM = """You are a deep-learning engineer. You are given one model for CIFAR-10 image classification and \
the description of another architecture, taken from a web source that reports a strong CIFAR-10 result for it. \
Replace the model's architecture by EXACTLY this architecture: same kind of blocks, depth, widths, downsampling, \
normalization, activation and head as described. Do not substitute another architecture (for example a standard \
ResNet-18) and do not keep parts of the old architecture. Where the description leaves a detail open, choose the \
standard choice for that architecture. The model is trained from scratch for exactly @EPOCHS@ epoch(s).

Return the complete new file in a single <nn> block.

Rules: keep class Net with the same constructor signature, and keep supported_hyperparameters, train_setup and learn \
exactly as they are, character for character. Hyperparameters and the input pipeline are fixed; use only names the \
file already reads from prm. LEMUR rejects a model that does not use every hyperparameter named in \
supported_hyperparameters: each of those names (for example dropout or momentum) must still be read from prm and \
actually used in the new model, e.g. a dropout layer with p=prm['dropout']. Use only PyTorch and torchvision, no \
pretrained weights. Define or import every name you use. Never hard-code the input resolution; derive what you need \
from in_shape.

After the code give one short <reason> block: which parts of the description you implemented and which details you \
had to choose. Begin your answer with <nn> and write no prose before it."""

FORCE_USER = """Model to replace (its training functions stay as they are):

<nn>
@CODE@
</nn>
@EXAMPLES@@KNOW@
Return the complete file with exactly this architecture."""

CAP_RULE = (" SIZE LIMIT: the new model must have at most as many parameters as the given model, or at most 1,000,000 "
            "parameters if the given model is smaller than that. A standard ResNet-18 (11.2M parameters) is therefore "
            "not allowed; design an architecture that is better within this budget.")

WEB_HEAD = ("\nARCHITECTURES FROM THE WEB: networks that published sources describe for CIFAR-10. Use one of them, "
            "adapt it, or combine ideas from several; name the source id you used in <reason>.\n")

arm = None
if "--arm" in sys.argv:
    i = sys.argv.index("--arm")
    arm = sys.argv[i + 1]
    del sys.argv[i:i + 2]
if arm not in ("own", "web", "small", "force", "cap"):
    raise SystemExit("--arm own|web|small|force|cap is required")
if arm in ("own", "web", "cap"):
    ef.SYSTEM = REPLACE_SYSTEM
    ef.USER = REPLACE_USER
    ef.KNOW_HEAD = WEB_HEAD
    ef.REPAIR = REPLACE_REPAIR
    ef.examples_for = lambda row, pool, n=2, max_changed=60: ("", [])
    if arm == "cap":
        ef.smoke = smoke_with_cap
        ef.SYSTEM = REPLACE_SYSTEM.replace("Return the complete new file in a single <nn> block.",
                                           CAP_RULE.strip() + "\n\nReturn the complete new file in a single <nn> block.")
    if arm in ("own", "cap") and "--extra_info" in sys.argv:
        raise SystemExit("arms own and cap take no --extra_info")
    if arm == "web" and "--extra_info" not in sys.argv:
        raise SystemExit("arm web needs --extra_info (e13_notes.py)")

if arm == "force":
    ef.SYSTEM = FORCE_SYSTEM
    ef.USER = FORCE_USER
    ef.KNOW_HEAD = "\nARCHITECTURE TO IMPLEMENT (from the web):\n"
    ef.REPAIR = REPLACE_REPAIR
    ef.examples_for = lambda row, pool, n=2, max_changed=60: ("", [])
    if "--extra_info" not in sys.argv:
        raise SystemExit("arm force needs --extra_info (e13_rank.py)")

if __name__ == "__main__":
    print(f"[e13] arm {arm}", flush=True)
    ef.main()
