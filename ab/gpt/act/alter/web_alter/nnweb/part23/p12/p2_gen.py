"""P2 generation: pretrained designer with the TRAINING FIXED to the record's (cluster LLM; smoke test and CPU checks
only, no training). = p1_gen.py (P1, md5 7189e106 after Amendment 1) with these changes (protocol P2):
- Training fixed as in E17: supported_hyperparameters, train_setup and learn must stay exactly as in the record
  (edit_fewshot's protected check is ON again: ast of the three functions identical to the model to improve); settings
  fixed to the record's (lr 0.01, batch 32, momentum 0.9, dropout 0.2, norm_256_flip; no <prm> block, p2_prm.py
  writes the record's settings for every design).
- The LLM designs the architecture only: any torchvision ImageNet backbones (weights="DEFAULT"), fusion and head.
- Unchanged from P1: size limit 30,207,483 (1.5 x record, CPU 256 x 256), one-pass check, MinHash <= 0.90 to the
  18,237 dataset networks, the model to improve, --refs, parents and earlier proposals of the round.
Usage (from ~/nn-gpt-exp5, PYTHONPATH=~/nn-gpt-exp5): as p1_gen.py.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "e15"))
import e15_mh as mh  # noqa: E402
from ab.gpt.util.knowledge.exp5 import edit_fewshot as ef  # noqa: E402

CAP = 30_207_483
SIM_MAX = 0.90
TRANSFORMS = ("norm_224", "norm_256", "norm_256_flip", "norm_256_224_flip", "norm_299", "norm_299_flip")


def pop_arg(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


SIGS = pop_arg("--sigs")
BASE = Path(pop_arg("--base")).expanduser()
BASE_ACC = float(pop_arg("--base_acc"))
REFS = pop_arg("--refs")
PARENTS = pop_arg("--parents")
SELFTEST = pop_arg("--selftest")
if not SIGS or "--extra_info" not in sys.argv:
    raise SystemExit("--sigs and --extra_info are required")
BASE_CODE = BASE.read_text()

P2_SYSTEM = """You are a neural-architecture designer. You are given the strongest CIFAR-10 image classifiers of a \
large dataset of trained networks. They are built on torchvision backbones with ImageNet-pretrained weights and are \
fine-tuned on CIFAR-10 for exactly one epoch; you see their size and their accuracy after that one epoch, and the \
model to improve. The TRAINING IS FIXED: every design is trained with exactly the supported_hyperparameters, \
train_setup and learn functions of the model to improve (SGD with momentum 0.9 at a constant learning rate 0.01 for \
all parameters, gradient clipping 3.0, batch 32, 256 x 256 inputs with random flips, one epoch). Keep these three \
functions exactly as they are, character for character, and keep every helper they use. Your task is the \
ARCHITECTURE only: first analyse what makes the strong models strong (choice and combination of backbones, how their \
features are fused, the head) and what limits the model to improve; then design a NEW architecture that reaches a \
higher accuracy than the model to improve after exactly one training epoch with this fixed training. This is \
research: many attempts fail and that is acceptable; what matters is that some are excellent.

Rules: class Net with the constructor Net(in_shape, out_shape, prm, device); at most 30,000,000 parameters in total \
(the model to improve has 20.1M). Use only PyTorch and torchvision; pretrained weights only from torchvision with \
weights="DEFAULT" (ImageNet); no other downloads, no other data. Define or import every name you use. Do not \
hard-code the input resolution; derive what you need from the input tensor. Designs that are too similar to an \
existing model, to the model to improve or to your earlier designs are rejected.

Return the complete file in a single <nn> block, then one short <reason> block: what you took from which model and \
why the design should be better under the fixed training. Begin your answer with <nn> and write no prose before it."""

P2_USER = """@KNOW@
MODEL TO IMPROVE (its training functions are fixed for every design): @ACC@ after 1 epoch (mean of 10 trainings), \
20.1M parameters, settings lr 0.01, batch 32, momentum 0.9, dropout 0.2, norm_256_flip (fixed for every design).
<nn>
@CODE@
</nn>

Design the new architecture now (exactly @EPOCHS@ training epoch(s), training functions unchanged). Begin with <nn>."""

P2_REPAIR = """Your model below does not meet a requirement.

<nn>
@CODE@
</nn>

Problem: @ERR@
@WHERE@
Fix the problem. Return the complete corrected file in a single <nn> block and a short <reason> block. Keep \
supported_hyperparameters, train_setup and learn exactly as in the model to improve. Never delete or weaken error \
checks and never disable parts of the model."""

ef.SYSTEM, ef.USER, ef.REPAIR, ef.KNOW_HEAD = P2_SYSTEM, P2_USER, P2_REPAIR, ""
# edit_fewshot.protected_dump stays as it is: the training functions must be identical to the record's (as E17)
_orig_load_rows = ef.load_rows


def load_rows_base(set_csv, task, dataset):
    """The record's database row with the base model's code and its verified accuracy (--base_acc)."""
    out = []
    for r in _orig_load_rows(set_csv, task, dataset):
        r = r.copy()
        r["nn_code"] = BASE_CODE
        r["accuracy"] = BASE_ACC
        out.append(r)
    return out


ef.load_rows = load_rows_base
ef.examples_for = lambda row, pool, n=2, max_changed=60: ("", [])


def build_jobs_one(rows, samples, seed, extra):
    """web_alter.build_jobs without its supporting-model draw (as e15_gen.py). Seeds seed + k."""
    from ab.gpt.act.alter.web_alter import family
    return [dict(row=row, sup=None, k=k, seed=seed + k,
                 extra=extra.get(row["nn"]) or extra.get(family(row["nn"])) or "")
            for row in rows for k in range(samples)]


ef.build_jobs = build_jobs_one

CHECK = r"""
import importlib.util, json, sys
import torch
torch.set_num_threads(2)
spec = importlib.util.spec_from_file_location("m", sys.argv[1]); m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
prm = {"lr": 0.01, "momentum": 0.9, "dropout": 0.2, "batch": 2, "transform": "norm_256_flip", "epoch": 1}
prm = {k: prm.get(k, 0.1) for k in m.supported_hyperparameters()} | prm
net = m.Net((1, 3, 256, 256), (10,), prm, torch.device("cpu"))
print("PARAMS " + json.dumps(sum(p.numel() for p in net.parameters())), flush=True)
from torch.optim.optimizer import register_optimizer_step_post_hook
steps = {}
register_optimizer_step_post_hook(lambda opt, args, kwargs: steps.__setitem__(id(opt), steps.get(id(opt), 0) + 1))
net.train_setup(prm)


class Loader:
    batch_size = 2
    dataset = list(range(4))
    def __init__(self):
        self.iters, self.batches = 0, 0
    def __len__(self):
        return 2
    def __iter__(self):
        self.iters += 1
        for _ in range(2):
            self.batches += 1
            yield torch.randn(2, 3, 128, 128), torch.randint(0, 10, (2,))


L = Loader()
net.learn(L)
print("PASS " + json.dumps({"iters": L.iters, "batches": L.batches, "steps": sum(steps.values()),
                            "max_steps_one_optimizer": max(steps.values(), default=0)}), flush=True)
"""


def cpu_check(code):
    """Parameters and the one-pass check on the CPU. Returns (params or None, pass dict or None, stderr tail)."""
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "m.py"
        f.write_text(code)
        try:
            p = subprocess.run([sys.executable, "-c", CHECK, str(f)], capture_output=True, text=True, timeout=900,
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        except subprocess.TimeoutExpired:
            return None, None, "timeout"
    n = ps = None
    for line in p.stdout.splitlines():
        if line.startswith("PARAMS "):
            n = json.loads(line[7:])
        if line.startswith("PASS "):
            ps = json.loads(line[5:])
    return n, ps, p.stderr[-600:]


_z = np.load(Path(SIGS).expanduser(), allow_pickle=False)
REF_NAMES, REF_SIGS = list(_z["names"]), _z["sigs"]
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
_orig_smoke = ef.smoke


def smoke_checked(code, row, workdir, timeout):
    res = _orig_smoke(code, row, workdir, timeout)
    if not res.get("ok"):
        return res
    n, ps, err = cpu_check(code)
    if n is None:
        return {"ok": False, "error": "the model could not be built on the CPU at 256 x 256 input: " + err[-300:]}
    res["params"] = n
    if n > CAP:
        return {"ok": False, "params": n, "error": f"the model has {n:,} parameters; the limit is 30,000,000. Use "
                                                   f"smaller backbones or fewer of them."}
    if ps is None:
        return {**res, "ok": False, "error": "train_setup or learn failed on a small CPU test (2 batches of 2 images): "
                                             + err[-300:]}
    res["one_pass"] = ps
    if ps["iters"] != 1 or ps["batches"] > 2 or ps["steps"] < 1 or ps["max_steps_one_optimizer"] > ps["batches"]:
        return {**res, "ok": False, "error": f"learn must make exactly one pass over train_data with at most one "
                                             f"step of each optimizer per batch (test: {ps['iters']} passes, "
                                             f"{ps['batches']} batches, {ps['max_steps_one_optimizer']} steps of one "
                                             f"optimizer). Training lasts one epoch."}
    sig = mh.signature(code)
    sims = mh.similarity(sig, REF_SIGS)
    i = int(sims.argmax())
    with _lock:
        prev = max((float(mh.similarity(sig, s[None, :])[0]), b) for b, s in _seen) if _seen else (0.0, "")
    res["max_sim_dataset"], res["max_sim_name"], res["max_sim_run"] = float(sims[i]), REF_NAMES[i], prev[0]
    if sims[i] > SIM_MAX:
        return {**res, "ok": False, "error": f"the design is too similar to an existing model ({REF_NAMES[i]}, code "
                                             f"similarity {sims[i]:.2f}). Design a different model."}
    if prev[0] > SIM_MAX:
        return {**res, "ok": False, "error": f"the design is too similar to an earlier design of this run (code "
                                             f"similarity {prev[0]:.2f}). Design a different model."}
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
        work = Path(tempfile.mkdtemp(prefix="p2_selftest_"))
        r = smoke_checked(Path(SELFTEST).expanduser().read_text(), row, work / "B0", 600)
        print(f"[p2 selftest] file {SELFTEST}: " + json.dumps(
            {k: v for k, v in r.items() if k in ("ok", "error", "params", "one_pass", "max_sim_dataset",
                                                  "max_sim_name", "max_sim_run", "cpu_fallback")}), flush=True)
        raise SystemExit(0)
    print("[p2] pretrained designer, training fixed", flush=True)
    ef.main()
