"""E19 generation: refinement ladder (cluster LLM; smoke test only, no training).
= e18_gen.py (76e28bbc) with three changes (protocol E19): (1) a refinement prompt (one or two targeted modifications of
the model to improve instead of a new design; training fixed as before); (2) similarity limits split: <= 0.90 to the
18,237 dataset networks as before, none to the model to improve, the references, the parents and earlier designs of
the round (Amendment 1), so that close refinements pass; (3) an unchanged copy (same ArchUID as the model to improve, a reference, a
parent or an earlier design of the round) is rejected.
E18 header, unchanged otherwise:
E18 generation: one generation of the architecture-only ladder (cluster LLM; smoke test only, no training).
= e17_gen.py (01bf4e84) with three changes (protocol E18): the accuracy shown for the model to improve comes from
--base_acc (its verified 1-epoch mean) instead of the fixed 0.7434; --refs FILE (lines "path<TAB>label") adds earlier
ladder models to the novelty references; the reference label of the given model is "the model to improve".
E17 header, unchanged otherwise:
- The given model (--base) is the record architecture with the E16 winner's training functions (E16b model C,
  md5 b5de218f); its 1-epoch accuracy shown is 74.34% (E16b, mean of 10). The training is fixed for every design:
  supported_hyperparameters, train_setup and learn must stay exactly as in the given model (edit_fewshot's protected
  check is ON); settings are fixed (lr 0.002, batch 128, momentum 0.75, norm_32_flip; no <prm> block).
- Designer prompt for the architecture only, with the block library and the parents (--extra_info, e15_library.py) and
  the no-default rule.
- Checks after the smoke test as E15 s2/s3 (size <= 5,000,000; MinHash similarity <= 0.90 to the dataset and to earlier
  proposals of the round; ResNet default), plus similarity <= 0.90 to the given model and to every parent (--parents;
  closes the E16 gap where a parent was copied); the default check ignores AdamW (it is in every model's training).
Usage (from ~/nn-gpt-exp5, PYTHONPATH=~/nn-gpt-exp5):
  python ~/e17/e17_gen.py --sigs SIGS.npz --base C.py [--parents PARENTS.json] --set SET.csv --extra_info LIB.json \
      --target_epochs 1 --max_new_tokens 8192 --vllm_url URL --vllm_model qwen38-27b --samples 10 --seed S --out DIR --name N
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "e15"))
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


ARM = "s3"  # E17 uses E15's s3 checks (novelty, default) for every proposal
SIGS = pop_arg("--sigs")
BASE = Path(pop_arg("--base")).expanduser()
BASE_ACC = float(pop_arg("--base_acc"))
REFS = pop_arg("--refs")
PARENTS = pop_arg("--parents")
SELFTEST = pop_arg("--selftest")
if not SIGS or "--extra_info" not in sys.argv:
    raise SystemExit("--sigs and --extra_info are required")
BASE_CODE = BASE.read_text()


CAP_RULE = (" SIZE LIMIT: the new model must have at most 5,000,000 parameters (a standard ResNet-18 has 11.2M and is "
            "therefore not allowed).")

ARCH_SYSTEM = """You are a neural-architecture designer refining a strong image classifier for CIFAR-10. You are \
given strong models from a large dataset of trained networks, with their size and their accuracy after exactly one \
training epoch from scratch, and the model to improve, which is better than all of them. The TRAINING IS FIXED: every \
design is trained with exactly the supported_hyperparameters, train_setup and learn functions of the model to improve \
(AdamW, a cosine learning-rate schedule within the one epoch, batch 128). Keep these three functions exactly as they \
are, character for character. Your task: make ONE or TWO targeted modifications to the ARCHITECTURE of the model to \
improve that you expect to raise its accuracy after exactly one training epoch with this training. Examples: change \
the width or the depth of one stage, change where the resolution is reduced, change the internal structure of one \
block, add or remove one mechanism (gating, squeeze-excitation, attention, another normalisation or activation, the \
drop-path rate), or take one building block from a strong model below. Keep everything else identical. Do not rewrite \
the architecture from scratch: small, well-reasoned changes to the best model are what works. Many attempts fail and \
that is acceptable; what matters is that some are better.

Rules: class Net with the constructor Net(in_shape, out_shape, prm, device); at most 5,000,000 parameters. Use only \
PyTorch and torchvision, no pretrained weights. Define or import every name you use. Never hard-code the input \
resolution; derive what you need from in_shape. An unchanged copy of the model to improve or of your earlier designs \
is rejected.

Return the complete file in a single <nn> block, then one short <reason> block: which modification(s) you made and why \
they should raise the accuracy. Begin your answer with <nn> and write no prose before it."""

ARCH_USER = """@KNOW@
MODEL TO IMPROVE (its training functions are fixed for every design): @ACC@ after 1 epoch (mean of 10 trainings).
<nn>
@CODE@
</nn>

Make your one or two modifications now (exactly @EPOCHS@ training epoch(s), training functions unchanged). Begin with \
<nn>."""

ARCH_REPAIR = """Your model below does not meet a requirement.

<nn>
@CODE@
</nn>

Problem: @ERR@
@WHERE@
Fix the problem. Return the complete corrected file in a single <nn> block and a short <reason> block. Keep \
supported_hyperparameters, train_setup and learn exactly as in the model to improve. Never delete or weaken error \
checks and never disable parts of the model."""

ef.SYSTEM, ef.USER, ef.REPAIR, ef.KNOW_HEAD = ARCH_SYSTEM, ARCH_USER, ARCH_REPAIR, ""
_orig_load_rows = ef.load_rows


def load_rows_base(set_csv, task, dataset):
    """The record's database row with the given model's code and its verified accuracy (--base_acc)."""
    rows = _orig_load_rows(set_csv, task, dataset)
    out = []
    for r in rows:
        r = r.copy()
        r["nn_code"] = BASE_CODE
        r["accuracy"] = BASE_ACC
        out.append(r)
    return out


ef.load_rows = load_rows_base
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
                        r"max_pool2d")  # E17: AdamW is in every model's fixed training
_z = np.load(Path(SIGS).expanduser(), allow_pickle=False)
REF_NAMES, REF_SIGS = list(_z["names"]), _z["sigs"]
N_DATA = len(REF_NAMES)
SIM_CLOSE = 1.0  # E19 Amendment 1 (20 Nov 22:20, before the start): no MinHash limit to the model to improve,
# references, parents and earlier designs (a one-line refinement scored 0.98); copies are caught by ArchUID


def arch_uid(src):
    try:
        from ab.nn.util.ArchUID import is_model_code, source_graph, wl_hash
        if is_model_code(src):
            g = source_graph(src)
            if len(g.keys):
                return wl_hash(g)
    except Exception:  # noqa: BLE001
        pass
    return None
_extra = [("the model to improve", BASE_CODE)]
if REFS:
    for line in Path(REFS).expanduser().read_text().splitlines():
        if line.strip():
            p, lab = line.split("\t", 1)
            _extra.append((lab.strip(), Path(p).expanduser().read_text()))
if PARENTS:
    _extra += [(f"parent {i + 1}", p["code"]) for i, p in enumerate(json.load(open(Path(PARENTS).expanduser())))]
REF_NAMES += [n for n, _ in _extra]
REF_SIGS = np.vstack([REF_SIGS] + [mh.signature(c)[None, :] for _, c in _extra])
_seen, _lock = [], threading.Lock()
_uids = {u for u in (arch_uid(c) for _, c in _extra) if u}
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
        i = int(sims[:N_DATA].argmax())
        j = N_DATA + int(sims[N_DATA:].argmax())
        with _lock:
            prev = max((float(mh.similarity(sig, s[None, :])[0]), b) for b, s in _seen) if _seen else (0.0, "")
        res["max_sim_dataset"], res["max_sim_name"] = float(sims[i]), REF_NAMES[i]
        res["max_sim_close"], res["max_sim_close_name"] = float(sims[j]), REF_NAMES[j]
        res["max_sim_run"] = prev[0]
        u = arch_uid(code)
        with _lock:
            dup = u is not None and u in _uids
        if dup:
            return {**res, "ok": False, "error": "the design is an unchanged copy of the model to improve or of an "
                                                 "earlier design (same architecture). Make a real modification."}
        if sims[i] > SIM_MAX:
            return {**res, "ok": False, "error": f"the design is too similar to an existing model ({REF_NAMES[i]}, "
                                                 f"code similarity {sims[i]:.2f}). Design a different architecture."}
        if sims[j] > SIM_CLOSE:
            return {**res, "ok": False, "error": f"the design is almost identical to {REF_NAMES[j]} (code similarity "
                                                 f"{sims[j]:.2f}). Make a real modification."}
        if prev[0] > SIM_CLOSE:
            return {**res, "ok": False, "error": f"the design is too similar to an earlier design of this run (code "
                                                 f"similarity {prev[0]:.2f}). Design a different architecture."}
        if RES.search(code) and LADDER.search(code) and not LIB_BLOCKS.search(code):
            return {**res, "ok": False, "error": "this is a standard ResNet-style design (residual blocks with the "
                                                 "64-128-256-512 progression) and uses none of the building blocks of "
                                                 "the strong models. Use their building blocks instead."}
        with _lock:
            _seen.append((workdir.name, sig))
            if u:
                _uids.add(u)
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
