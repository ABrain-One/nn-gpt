"""E15 generation (cluster LLM; CPU/GPU smoke test only, no training). Built on edit_fewshot.py like e13_gen.py.

Usage (from ~/nn-gpt-exp5, PYTHONPATH=~/nn-gpt-exp5):
  python ~/e15/e15_gen.py --arm s0|s1|s2|s3 --sigs ~/e15/dataset_sigs.npz [--e13_gen ~/e13/e13_gen.py] \
      --set SET.csv [--extra_info LIBRARY.json] --target_epochs 1 --max_new_tokens 8192 --vllm_url URL \
      --vllm_model qwen38-27b --samples 10 --seed S --out DIR --name NAME
Arms (protocol E15):
  s0  the E13 own prompt (REPLACE_SYSTEM/USER/REPAIR read verbatim from e13_gen.py) + the size limit; training
      functions must stay unchanged (edit_fewshot's protected check).
  s1  designer prompt with the block library (--extra_info) and a free training recipe (protected check off; the
      functions must exist); <prm> JSON block with lr, batch, momentum, transform.
  s2  s1 + no default layouts + checks after the smoke test: code similarity (MinHash, e15_mh.py) <= 0.90 to every
      dataset model (--sigs) and every earlier proposal of the run; not a ResNet default (residual additions with the
      64-128-256-512 progression and none of the library blocks).
  s3  s2 (parents come in through --extra_info, built by e15_library.py).
Every arm: at most 5,000,000 parameters (counted on CPU after the smoke test). A failed check is returned to the LLM
as a repair request (edit_fewshot's --max_repairs, default 2).
"""
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e15_mh as mh  # noqa: E402
from ab.gpt.util.knowledge.exp5 import edit_fewshot as ef  # noqa: E402

CAP = 5_000_000
SIM_MAX = 0.90


def pop_arg(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


ARM = pop_arg("--arm")
SELFTEST = pop_arg("--selftest")  # FILE: run the checks of this arm on FILE (no LLM), print the result, exit
SIGS = pop_arg("--sigs")
E13_GEN = Path(pop_arg("--e13_gen", "~/e13/e13_gen.py")).expanduser()
if ARM not in ("s0", "s1", "s2", "s3"):
    raise SystemExit("--arm s0|s1|s2|s3 is required")
if ARM in ("s1", "s2", "s3") and "--extra_info" not in sys.argv and not SELFTEST:
    raise SystemExit(f"arm {ARM} needs --extra_info (e15_library.py)")
if ARM == "s0" and "--extra_info" in sys.argv:
    raise SystemExit("arm s0 takes no --extra_info")
if ARM in ("s2", "s3") and not SIGS:
    raise SystemExit(f"arm {ARM} needs --sigs (e15_sigs.py)")


def e13_const(name):
    tree = ast.parse(E13_GEN.read_text())
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == name for t in n.targets):
            return ast.literal_eval(n.value)
    raise SystemExit(f"{name} not found in {E13_GEN}")


CAP_RULE = (" SIZE LIMIT: the new model must have at most 5,000,000 parameters (a standard ResNet-18 has 11.2M and is "
            "therefore not allowed).")

DESIGN_SYSTEM = """You are a neural-architecture designer. You are given strong CIFAR-10 image classifiers from a large \
dataset of trained networks, with their size and their accuracy after exactly one training epoch from scratch. First \
analyse which building blocks make them strong. Then design a NEW image classifier that combines the strongest \
building blocks into an architecture that is not a copy of any of them and that reaches a higher accuracy after \
exactly one training epoch than all of them. You also design its training: write train_setup and learn for exactly \
one pass over the training data (optimizer, learning-rate schedule within that one epoch, loss), and choose the \
hyperparameters. This is research: many attempts fail and that is acceptable; what matters is that some are excellent.

Rules: class Net with the constructor Net(in_shape, out_shape, prm, device); the functions supported_hyperparameters(), \
Net.train_setup(self, prm) and Net.learn(self, train_data) must exist (you may write their bodies); learn makes one pass \
over train_data. Every name returned by supported_hyperparameters must be read from prm and actually used. At most \
5,000,000 parameters. Use only PyTorch and torchvision, no pretrained weights. Define or import every name you use. \
Never hard-code the input resolution; derive what you need from in_shape.@NODEFAULT@

Return the complete file in a single <nn> block. Then give the hyperparameters in a <prm> block as JSON: \
{"lr": <float>, "batch": <16, 32, 64 or 128>, "momentum": <float in [0, 1)>, "transform": <"norm_32" or \
"norm_32_flip">}; prm['momentum'] is passed to your code, use it as your optimizer needs. Then one short <reason> block: \
which building blocks you took from which model and why the combination should be better. Begin your answer with <nn> \
and write no prose before it."""

NODEFAULT = (" Do not use a standard ResNet, VGG or DarkNet layout and do not use the 64-128-256-512 channel "
             "progression; designs that are too similar to an existing model are rejected.")

DESIGN_USER = """@KNOW@
Design the new model now (exactly @EPOCHS@ training epoch(s)). Begin with <nn>."""

DESIGN_REPAIR = """Your model below does not meet a requirement.

<nn>
@CODE@
</nn>

Problem: @ERR@
@WHERE@
Fix the problem. Return the complete corrected file in a single <nn> block, then the <prm> block and a short <reason> \
block. Never delete or weaken error checks and never disable parts of the model."""

if ARM == "s0":
    ef.SYSTEM = e13_const("REPLACE_SYSTEM").replace(
        "Return the complete new file in a single <nn> block.",
        CAP_RULE.strip() + "\n\nReturn the complete new file in a single <nn> block.")
    ef.USER = e13_const("REPLACE_USER")
    ef.REPAIR = e13_const("REPLACE_REPAIR")
else:
    ef.SYSTEM = DESIGN_SYSTEM.replace("@NODEFAULT@", NODEFAULT if ARM in ("s2", "s3") else "")
    ef.USER = DESIGN_USER
    ef.REPAIR = DESIGN_REPAIR
    ef.KNOW_HEAD = ""
    ef.protected_dump = lambda code: None  # training functions may change (must still exist: validate_model)
ef.examples_for = lambda row, pool, n=2, max_changed=60: ("", [])


def build_jobs_one(rows, samples, seed, extra):
    """web_alter.build_jobs without its supporting-model draw, which needs at least two networks (E15 has one given
    model; edit_fewshot does not use the supporting model). Seeds as in build_jobs: seed + k."""
    from ab.gpt.act.alter.web_alter import family
    return [dict(row=row, sup=None, k=k, seed=seed + k,
                 extra=extra.get(row["nn"]) or extra.get(family(row["nn"])) or "")
            for row in rows for k in range(samples)]


ef.build_jobs = build_jobs_one

BUILD = r"""
import importlib.util, json, sys
import torch
spec = importlib.util.spec_from_file_location("m", sys.argv[1]); m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
prm = {"lr": 0.01, "momentum": 0.9, "dropout": 0.1, "batch": 64, "transform": "norm_32", "epoch": 1}
prm = {k: prm.get(k, 0.1) for k in m.supported_hyperparameters()} | prm
net = m.Net((1, 3, 32, 32), (10,), prm, torch.device("cpu"))
print("PARAMS " + json.dumps(sum(p.numel() for p in net.parameters())))
"""


def count_params(code):
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "m.py"
        f.write_text(code)
        try:
            p = subprocess.run([sys.executable, "-c", BUILD, str(f)], capture_output=True, text=True, timeout=300,
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        except subprocess.TimeoutExpired:
            return None
    for line in p.stdout.splitlines():
        if line.startswith("PARAMS "):
            return json.loads(line[7:])
    return None


RES = re.compile(r"\+=\s*(identity|shortcut|residual|skip|x\b)|\+\s*(self\.)?(shortcut|downsample|skip|residual)\b|"
                 r"\+\s*identity\b|out\s*\+\s*x\b|x\s*\+\s*self\.")
LADDER = re.compile(r"64[^\n]{0,40}128[^\n]{0,40}256[^\n]{0,40}512|\[\s*2\s*,\s*2\s*,\s*2\s*,\s*2\s*\]")
LIB_BLOCKS = re.compile(r"stack\([^)]*\)\s*\.mean\(|Fractal|DropPath|drop_path|GELU|gelu\(|SiLU|silu\(|MaxPool2d|"
                        r"max_pool2d|optim\.AdamW")
if ARM in ("s2", "s3"):
    _z = np.load(Path(SIGS).expanduser(), allow_pickle=False)
    REF_NAMES, REF_SIGS = list(_z["names"]), _z["sigs"]
_seen, _lock = [], threading.Lock()
_orig_smoke = ef.smoke


def smoke_checked(code, row, workdir, timeout):
    res = _orig_smoke(code, row, workdir, timeout)
    if not res.get("ok"):
        return res
    n = count_params(code)
    if n is None:
        return {"ok": False, "error": "the model could not be built on the CPU to count its parameters"}
    res["params"] = n
    if n > CAP:
        return {"ok": False, "params": n, "error": f"the model has {n:,} parameters; the limit is 5,000,000. Make it "
                                                   f"smaller (fewer channels, blocks or layers)."}
    if ARM in ("s2", "s3"):
        sig = mh.signature(code)
        sims = mh.similarity(sig, REF_SIGS)
        i = int(sims.argmax())
        with _lock:
            prev = max((float(mh.similarity(sig, s[None, :])[0]), b) for b, s in _seen) if _seen else (0.0, "")
        res["max_sim_dataset"], res["max_sim_name"] = float(sims[i]), REF_NAMES[i]
        res["max_sim_run"] = prev[0]
        if sims[i] > SIM_MAX:
            return {**res, "ok": False, "error": f"the design is too similar to an existing model in the dataset "
                                                 f"(code similarity {sims[i]:.2f}). Design a different architecture."}
        if prev[0] > SIM_MAX:
            return {**res, "ok": False, "error": f"the design is too similar to an earlier design of this run (code "
                                                 f"similarity {prev[0]:.2f}). Design a different architecture."}
        if RES.search(code) and LADDER.search(code) and not LIB_BLOCKS.search(code):
            return {**res, "ok": False, "error": "this is a standard ResNet-style design (residual blocks with the "
                                                 "64-128-256-512 progression) and uses none of the building blocks of "
                                                 "the strong models. Use their building blocks instead."}
        with _lock:
            _seen.append((workdir.name, sig))
    return res


ef.smoke = smoke_checked

if __name__ == "__main__":
    if SELFTEST:
        from ab.gpt.act.alter.web_alter import load_rows
        st = pop_arg("--set")
        rows = load_rows(st, "img-classification", "cifar-10")
        row = rows[0] if isinstance(rows, list) else rows.iloc[0]
        work = Path(tempfile.mkdtemp(prefix="e15_selftest_"))
        r = smoke_checked(Path(SELFTEST).expanduser().read_text(), row, work / "B0", 300)
        print(f"[e15 selftest] arm {ARM} file {SELFTEST}: " + json.dumps(
            {k: v for k, v in r.items() if k in ("ok", "error", "params", "max_sim_dataset", "max_sim_name",
                                                  "max_sim_run", "cpu_fallback")}), flush=True)
        raise SystemExit(0)
    print(f"[e15] arm {ARM}", flush=True)
    ef.main()
