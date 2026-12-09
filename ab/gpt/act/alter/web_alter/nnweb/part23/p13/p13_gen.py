"""P13 generation: does the designer do better when it is GIVEN THE WEAKNESS ANALYSIS of the model to improve?
(protocol P13_protocol.md; Dr. Ignatov, meeting 8 Dec 2026). = p12_gen.py (b80da002) with:
- base = the record + the one-epoch recipe (base_p13.py; P4 cell B with the general train_setup), 97.07% (mean of 35).
- --arm W|N, both with P2's plain designer task (no similarity gate). W: the prompt also contains the weakness analysis
  of the record as it stood on 7 Dec 2026 (P3-P9 results; nothing from P10/P11, no backbone named as a solution).
  N: the identical prompt without that section. Same seeds in both arms.
- restore of the base's training functions, TOTAL_EPOCHS restore and the "backbone*" check as in P12.
"""
import ast
import json
import random
import re
import sys
import time
from pathlib import Path


def _arg(name):
    i = sys.argv.index(name)
    v = sys.argv[i + 1]
    del sys.argv[i:i + 2]
    return v


ARM = _arg("--arm")
assert ARM in ("W", "N"), ARM
THINK_ON = False
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.home() / "p2"))
import p5_sim  # noqa: E402
import p2_gen as g  # noqa: E402  (installs P2's prompts and checks into edit_fewshot)

ef = g.ef
from ab.gpt.util.Const import new_nn_file, new_out_file  # noqa: E402
from ab.gpt.util.knowledge.exp2 import delta_alter as d2  # noqa: E402
from ab.gpt.util.knowledge.exp3 import edit_alter as ea  # noqa: E402
from ab.gpt.act.alter.web_alter import family  # noqa: E402

TRAINING = """The TRAINING IS FIXED: every design is trained with exactly the supported_hyperparameters, \
train_setup and learn functions (and the constant TOTAL_EPOCHS) of the model to improve: SGD with momentum 0.9 and \
weight decay 1e-4, cross-entropy with label smoothing 0.1, learning rate 0.01 for the parameters of every attribute \
whose name starts with "backbone" (the pretrained backbones) and 0.05 for all other parameters (new layers, fusion, \
heads, classifier), linear warm-up over the first 10% of the steps then cosine decay to 0, gradient clipping 3.0, \
batch 32, 256 x 256 inputs with random flips, one epoch. Keep these functions exactly as they are, character for \
character, and keep every helper they use; they read self.device and self.use_amp, so set both in __init__ as the \
model to improve does. The settings include dropout: read prm["dropout"] in your design (for example the dropout rate \
of the head), because designs that do not use it are rejected. Store every pretrained torchvision backbone in an attribute whose name \
starts with "backbone" (for example self.backbone_a, self.backbone_b); designs that store one elsewhere are rejected."""

HEAD = """You are a neural-architecture designer. You are given the strongest CIFAR-10 image classifiers of a \
large dataset of trained networks. They are built on torchvision backbones with ImageNet-pretrained weights and are \
fine-tuned on CIFAR-10 for exactly one epoch; you see their size and their accuracy after that one epoch, and the \
model to improve: the record of the dataset (EfficientNet-B3 and EfficientNet-B1 in two branches, 20.1M parameters) \
with the training below (97.07% after one epoch, mean of 35 trainings). """

WEAKNESS = """ANALYSIS OF THE MODEL TO IMPROVE (measured in earlier experiments; use it):
1. Branch B is dead weight. EfficientNet-B1's output is already globally pooled (1280 x 1 x 1); the model copies it \
to a 14 x 14 map, passes it through two randomly initialised fractal units without BatchNorm and pools it again. This \
adds no spatial information. Removing the fractal part changed nothing measurable (+0.08 points, 95% CI -0.02 to \
+0.17, 25 trainings each): about 2.9M parameters bring nothing.
2. The fusion is a plain concatenation of two global feature vectors followed by one linear layer.
3. The readout is not the limit. Under the earlier constant-learning-rate training, changes of the head and the \
readout (a classifier initialised from ImageNet, frozen early stages, multi-scale features from several stages of the \
backbone, step-by-step refinements, ideas combined from other networks) all stayed at or below the model's accuracy. Freezing the BatchNorm statistics lowered it by about 1.5 points: \
the backbones must adapt to the upsampled 32-pixel images.
4. The accuracy is set by the pretrained features. Across many different architectures built around EfficientNet-B3 \
(ImageNet top-1 82.0%) and EfficientNet-B1 (79.8%), the best verified accuracy always stayed at this model's level. \
The training (the recipe in the fixed training functions) raised this same architecture by about 0.27 points.

"""

TASK_F = """Your task is an ESSENTIALLY NEW ARCHITECTURE, not a small modification. Small changes (another head, another \
dropout, one layer more or less, removing a branch) are not wanted: their effect cannot be told apart from training \
noise. An essential change is, for example: a different backbone family or a different combination of backbones; \
features taken from several stages of the backbones (multi-scale) instead of only the last one; a different fusion \
topology (cross-attention between backbones, gating, a feature pyramid, a transformer or attention block over the \
features); new block types; or a structural idea carried over from another strong network or from your own \
knowledge of the literature. Combine ideas from different networks where that helps. Make your BEST essential change \
even if you are not sure that it raises the accuracy: we need new architectures, and a new architecture with the same \
accuracy is also a result. First analyse the strong models and the model to improve, then design. Designs whose code \
stays similar to the model to improve are rejected automatically.

If you really cannot propose an essentially different architecture, answer only with an empty block: <nn></nn>.

"""

TASK_P = """Your task is the ARCHITECTURE only: first analyse what makes the strong models strong (choice and \
combination of backbones, how their features are fused, the head) and what limits the model to improve; then design a \
NEW architecture that reaches a higher accuracy than the model to improve after exactly one training epoch with this \
fixed training. This is research: many attempts fail and that is acceptable; what matters is that some are excellent.

"""

RULES = """Rules: class Net with the constructor Net(in_shape, out_shape, prm, device); at most 30,000,000 parameters \
in total (the model to improve has 20.1M). Use only PyTorch and torchvision; pretrained weights only from torchvision \
with weights="DEFAULT" (ImageNet); no other downloads, no other data. Define or import every name you use. Do not \
hard-code the input resolution; derive what you need from the input tensor. Designs that are too similar to an \
existing model, to the model to improve or to your earlier designs are rejected.

"""

RET_F = """Return the complete file in a single <nn> block, then one short <reason> block: what is essentially new, what you \
took from which model or idea, and why. Begin your answer with <nn> and write no prose before it."""

RET_P = """Return the complete file in a single <nn> block, then one short <reason> block: what you took from which model and \
why the design should be better under the fixed training. Begin your answer with <nn> and write no prose before it."""

P12_SYSTEM = HEAD + TRAINING + "\n\n" + (WEAKNESS if ARM == "W" else "") + TASK_P + RULES + RET_P

P12_USER = """@KNOW@
MODEL TO IMPROVE (its training functions are fixed for every design): @ACC@ after 1 epoch (mean of 35 trainings), \
20.1M parameters, settings lr 0.01, batch 32, momentum 0.9, dropout 0.2, norm_256_flip (fixed for every design).
<nn>
@CODE@
</nn>

Design the new architecture now (exactly @EPOCHS@ training epoch(s), training functions unchanged). Begin with <nn>."""

P12_REPAIR = """Your model below does not meet a requirement.

<nn>
@CODE@
</nn>

Problem: @ERR@
@WHERE@
Fix the problem. Return the complete corrected file in a single <nn> block and a short <reason> block. Keep \
supported_hyperparameters, train_setup, learn and TOTAL_EPOCHS exactly as in the model to improve, and store every \
pretrained backbone in an attribute whose name starts with "backbone". Never delete or weaken error checks and never \
disable parts of the model."""

ef.SYSTEM, ef.USER, ef.REPAIR = P12_SYSTEM, P12_USER, P12_REPAIR
SIM_ESSENTIAL = 0.60
# Pretrained backbones under "backbone*" (runtime check inside P2's CPU check, which builds the model anyway): every
# parameter of a module whose class comes from torchvision.models must belong to an attribute starting with "backbone".
BB_CHECK = r"""
_bad = sorted({pn.split(".")[0] for mn, mod in net.named_modules() if type(mod).__module__.startswith("torchvision.models")
               for pn, _ in mod.named_parameters(prefix=mn) if not pn.startswith("backbone")})
if _bad:
    sys.stderr.write("BACKBONE_NAMES " + ",".join(_bad) + "\n"); sys.exit(3)
"""
_anchor = 'print("PARAMS " + json.dumps(sum(p.numel() for p in net.parameters())), flush=True)\n'
assert g.CHECK.count(_anchor) == 1
g.CHECK = g.CHECK.replace(_anchor, _anchor + BB_CHECK)
BB_RE = re.compile(r"BACKBONE_NAMES ([\w,]+)")


def backbone_error(res):
    m = BB_RE.search(str(res.get("error", "")))
    if not m:
        return None
    names = ", ".join(f"self.{x}" for x in m.group(1).split(","))
    return (f"pretrained torchvision layers are stored in {names}; store every pretrained backbone in an attribute "
            f"whose name starts with 'backbone' (for example self.backbone_b), so that the fixed training gives it the "
            f"backbone learning rate")


EMPTY_NN = re.compile(r"<nn>\s*</nn>")
THINK = re.compile(r"<think>(.*?)</think>", re.S)


def generate(backend, msgs, seed, think):
    """QwenBackend.generate with thinking switched on or off; returns (answer, reasoning, finish, n_in, max_out)."""
    kw = {"chat_template_kwargs": {"enable_thinking": bool(think)}}
    n_in = backend.count(msgs)
    max_out = min(backend.a.max_new_tokens if think else 8192, backend.ctx - n_in - backend.a.ctx_margin)
    if max_out < backend.a.min_new_tokens:
        raise ea.ContextFull(f"context full: prompt {n_in} tokens, only {max_out} left for the answer")
    body = dict(model=backend.model, messages=msgs, max_tokens=max_out, temperature=backend.a.temperature,
                top_p=backend.a.top_p, top_k=backend.a.top_k, seed=seed, **kw)
    r = ea._http(backend.base + "/chat/completions", body, timeout=backend.a.timeout)
    c = r["choices"][0]
    msg = c["message"]
    answer = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if think and not reasoning:  # this server returns the thinking untagged in the content (live test, 1 Dec)
        if "</think>" in answer:
            i = answer.rfind("</think>")
            reasoning, answer = answer[:i].replace("<think>", "").strip(), answer[i + 8:]
        else:  # cut off while thinking: all of it is reasoning
            reasoning, answer = answer.replace("<think>", "").strip(), ""
    return answer, reasoning, c.get("finish_reason"), n_in, max_out


_p2_smoke = ef.smoke


def smoke_p5(code, row, workdir, timeout):
    res = _p2_smoke(code, row, workdir, timeout)
    bb = backbone_error(res)
    if bb:
        res = {**res, "ok": False, "error": bb}
    j = p5_sim.jaccard(g.BASE_CODE, code)  # "record" in the field names = the P12 base (kept for the P7/P9 summaries)
    res["jacc_record"], res["band_record"] = round(j, 4), p5_sim.band(j)
    if False and res.get("ok") and j >= SIM_ESSENTIAL:  # P13: no similarity gate in either arm
        return {**res, "ok": False, "error": f"the design is not an essential change: its code similarity to the "
                                             f"model to improve is {j:.2f} (an essential change needs below "
                                             f"{SIM_ESSENTIAL:.2f}). Make an essentially new architecture, or answer "
                                             f"only with <nn></nn>."}
    return res


ef.smoke = smoke_p5


def run_job(backend, job, out_dir, idx, a, pool):
    """edit_fewshot.run_job (5f5bd76e) as in P5/P9 (thinking off)."""
    row, base = job["row"], job["row"]["nn_code"]
    rec = dict(B=idx, nn=row["nn"], fam=family(row["nn"]), sample=job["k"], seed=job["seed"], arm=ARM,
               extra_info=bool(job["extra"]), declined=False)
    know = (ef.KNOW_HEAD + job["extra"].strip() + "\n") if job["extra"] else ""
    system = ef.fill(ef.SYSTEM, EPOCHS=a.target_epochs)
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": ef.fill(ef.USER, ACC=f"{float(row['accuracy']):.4f}", CODE=base, EXAMPLES="",
                                                KNOW=know, EPOCHS=a.target_epochs)}]
    work = out_dir / "work" / f"B{idx}"
    current, code, attempts, transcript = base, None, [], []
    t0 = time.time()
    for rnd in range(a.max_repairs + 1):
        try:
            out, reasoning, finish, n_in, max_out = generate(backend, msgs, job["seed"] + 1000 * rnd, THINK_ON and rnd == 0)
        except Exception as e:
            attempts.append({"round": rnd, "stage": "llm", "error": f"{type(e).__name__}: {e}"[:300]})
            break
        transcript.append({"round": rnd, "user": msgs[-1]["content"], "answer": out, "reasoning": reasoning,
                           "thinking": THINK_ON and rnd == 0, "finish": finish, "prompt_tokens": n_in, "max_tokens": max_out})
        if EMPTY_NN.search(out) and not ef.parse_full(out):
            attempts.append({"round": rnd, "stage": "declined"})
            rec["declined"] = True
            code = None
            break
        new, err = ef.apply_answer(current, out)
        if not new:
            cut = finish == "length"
            attempts.append({"round": rnd, "stage": "apply", "ok": False, "truncated": cut,
                             "error": "answer cut off at the output limit" if cut else err})
            msgs = [{"role": "system", "content": system},
                    {"role": "user", "content": ef.fill(ef.REPAIR, CODE=current, WHERE="",
                                                        ERR=f"your previous answer could not be used: {err}")}]
            continue
        code = current = new
        res = ef.smoke(code, row, work / f"r{rnd}", a.smoke_timeout)
        attempts.append({"round": rnd, "stage": "smoke", **res})
        if res.get("ok") or res.get("infra"):
            break
        where = f"Location: {res['where']}\n" if res.get("where") else ""
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": ef.fill(ef.REPAIR, CODE=current, ERR=res["error"], WHERE=where)}]
    smokes = [x for x in attempts if x["stage"] == "smoke"]
    d = out_dir / ("synth_nn" if code else "failed") / f"B{idx}"
    d.mkdir(parents=True, exist_ok=True)
    (d / new_out_file).write_text("\n\n===== next round =====\n\n".join(t["answer"] for t in transcript))
    (d / "transcript.json").write_text(json.dumps(transcript, indent=1))
    (d / "attempts.json").write_text(json.dumps(attempts, indent=1))
    (d / f"original_{row['nn']}.py").write_text(base)
    row.to_pickle(d / "dataframe.df")
    if code:
        (d / new_nn_file).write_text(code)
    rec.update(code=bool(code), rounds=len(transcript), examples=[],
               apply_failures=sum(x["stage"] == "apply" for x in attempts),
               truncated=sum(bool(x.get("truncated")) for x in attempts),
               llm_errors=sum(x["stage"] == "llm" for x in attempts),
               finish=[t["finish"] for t in transcript], prompt_tokens=[t["prompt_tokens"] for t in transcript],
               reasoning_chars=[len(t["reasoning"]) for t in transcript],
               smoke_first=smokes[0].get("ok") if smokes else None, smoke_last=smokes[-1].get("ok") if smokes else None,
               smoke_infra=any(x.get("infra") for x in smokes),
               jacc_record=smokes[-1].get("jacc_record") if smokes else None,
               changed_lines=d2.changed_lines(base, code) if code else None, seconds=round(time.time() - t0, 1))
    return rec


ef.run_job = run_job

_orig_apply = ef.apply_answer
PROT_MSG = "supported_hyperparameters, train_setup or learn was changed"
RESTORED = {"n": 0}


def _spans(code):
    tree = ast.parse(code)
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ef.PROTECTED and node.name not in out:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            out[node.name] = (start, node.end_lineno, node.col_offset)
    return out


def restore(new, ref):
    """Replace the protected functions of `new` by the ones of `ref` (re-indented); None if not possible."""
    try:
        sn, sr = _spans(new), _spans(ref)
    except SyntaxError:
        return None
    if set(sn) != set(sr):
        return None
    nl, rl = new.splitlines(), ref.splitlines()
    for name, (a, b, col) in sorted(sn.items(), key=lambda t: -t[1][0]):
        ra, rb, rcol = sr[name]
        block = [(" " * col + ln[rcol:]) if ln.strip() else "" for ln in rl[ra - 1:rb]]
        nl[a - 1:b] = block
    out = "\n".join(nl) + "\n"
    return out if ef.protected_dump(out) == ef.protected_dump(ref) else None


def fix_total_epochs(code):
    """The schedule constant of the fixed training: exactly one module-level TOTAL_EPOCHS = 1 (restored if changed)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    hits = [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TOTAL_EPOCHS"
                                                                         for t in n.targets)]
    if len(hits) == 1 and isinstance(hits[0].value, ast.Constant) and hits[0].value.value == 1 and len(hits[0].targets) == 1:
        return code
    lines = code.splitlines()
    for n in sorted(hits, key=lambda n: -n.lineno):
        del lines[n.lineno - 1:n.end_lineno]
    RESTORED["epochs"] = RESTORED.get("epochs", 0) + 1
    print(f"[p13] TOTAL_EPOCHS restored to 1 (#{RESTORED['epochs']})", flush=True)
    return "\n".join(lines).rstrip() + "\n\nTOTAL_EPOCHS = 1\n"


def complete_from_base(code, base):
    """Module-level definitions of the model to improve (functions, classes, imports) that the design uses, or that the
    harness requires (supported_hyperparameters), but does not define are copied from the model to improve (same text,
    same order). The design's own definitions are never replaced. Returns (code, names added)."""
    try:
        t, tb = ast.parse(code), ast.parse(base)
    except SyntaxError:
        return code, []

    def defined(tree):
        out = set()
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out.add(n.name)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                out |= {(a.asname or a.name).split(".")[0] for a in n.names}
            elif isinstance(n, ast.Assign):
                out |= {x.id for x in n.targets if isinstance(x, ast.Name)}
        return out

    def used(tree):
        return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}

    base_defs = {n.name: n for n in tb.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name != "Net"}
    base_imps = {}
    for n in tb.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                base_imps.setdefault((a.asname or a.name).split(".")[0], n)
    have, need = defined(t), used(t) | {"supported_hyperparameters"}
    add_defs, add_imps, names = [], [], []
    changed = True
    while changed:
        changed = False
        for name in sorted(need - have):
            if name in base_defs:
                add_defs.append(base_defs[name]); need |= used(base_defs[name])
            elif name in base_imps:
                if base_imps[name] not in add_imps:
                    add_imps.append(base_imps[name])
            else:
                continue
            have.add(name); names.append(name); changed = True
    if not names:
        return code, []
    order = {id(n): i for i, n in enumerate(tb.body)}
    bl = base.splitlines()
    seg = lambda n: "\n".join(bl[min([n.lineno] + [d.lineno for d in getattr(n, "decorator_list", [])]) - 1:n.end_lineno])
    pos = 0
    for n in t.body:  # after the design's leading imports / docstring
        if isinstance(n, (ast.Import, ast.ImportFrom)) or (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)):
            pos = n.end_lineno
        else:
            break
    block = ["", "# --- restored from the model to improve (used but not defined in the design) ---"]
    block += [seg(n) for n in sorted(add_imps, key=lambda n: order[id(n)])]
    block += ["\n" + seg(n) for n in sorted(add_defs, key=lambda n: order[id(n)])] + [""]
    lines = code.splitlines()
    return "\n".join(lines[:pos] + block + lines[pos:]).rstrip() + "\n", names


def ensure_attrs(code):
    """The fixed training functions read self.device and self.use_amp, which the model to improve sets in Net.__init__.
    If the design's __init__ does not set them, the base's two lines are inserted (after super().__init__())."""
    try:
        t = ast.parse(code)
    except SyntaxError:
        return code, []
    net = next((n for n in t.body if isinstance(n, ast.ClassDef) and n.name == "Net"), None)
    init = next((n for n in net.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None) if net else None
    if init is None or len(init.args.args) < 5:
        return code, []
    prm_n, dev_n = init.args.args[3].arg, init.args.args[4].arg
    assigned = {x.attr for n in ast.walk(init) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
                and isinstance(n.value, ast.Name) and n.value.id == "self" for x in [n]}
    need = []
    if "device" not in assigned:
        need.append(("device", f"self.device = {dev_n}"))
    if "use_amp" not in assigned:
        need.append(("use_amp", f'self.use_amp = {prm_n}.get("use_amp", False)'))
    if not need:
        return code, []
    sup = next((s for s in init.body if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
                and isinstance(s.value.func, ast.Attribute) and s.value.func.attr == "__init__"
                and "super" in ast.dump(s.value.func.value)), None)
    first = init.body[0]
    if sup is not None:
        at, col = sup.end_lineno, sup.col_offset
    elif isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        at, col = first.end_lineno, first.col_offset  # after a docstring
    else:
        at, col = first.lineno - 1, first.col_offset
    lines = code.splitlines()
    lines[at:at] = [" " * col + s + "  # restored: read by the fixed training functions" for _, s in need]
    return "\n".join(lines) + "\n", [k for k, _ in need]


def finalize(code, current, tag):
    """Every design that passed the answer check: complete base helpers (again, after a restore of the training
    functions), ensure self.device / self.use_amp, TOTAL_EPOCHS = 1."""
    code, added = complete_from_base(code, current)
    code, attrs = ensure_attrs(code)
    if added or attrs:
        RESTORED["final"] = RESTORED.get("final", 0) + 1
        print(f"[{tag}] completed after the check: {', '.join(added + ['self.' + a for a in attrs])} (#{RESTORED['final']})",
              flush=True)
    return fix_total_epochs(code)


def apply_answer_p7b(current, answer):
    full = ef.parse_full(answer)
    if full:
        comp, added = complete_from_base(full, current)
        if added:
            RESTORED["helpers"] = RESTORED.get("helpers", 0) + 1
            print(f"[p13] restored from the model to improve (used but not defined): {', '.join(added)} "
                  f"(#{RESTORED['helpers']})", flush=True)
            head, sep, tail = answer.rpartition(full)  # parse_full takes the LAST <nn> block: complete that one
            answer = head + comp + tail
    new, err = _orig_apply(current, answer)
    if new is not None:
        new = finalize(new, current, "p13")
    if new is None and err and err.startswith(PROT_MSG):
        full = ef.parse_full(answer)
        cand = full if full else None
        if cand is None:
            return new, err
        fixed = restore(cand, current)
        if fixed is None:
            return new, err
        if fixed.strip() == current.strip():
            return None, "the edits change nothing"
        bad = ef.validate_model(fixed)
        if bad:
            return None, bad
        RESTORED["n"] += 1
        print(f"[p13] training functions restored to the base's (#{RESTORED['n']})", flush=True)
        return finalize(fixed, current, "p13"), None
    return new, err


ef.apply_answer = apply_answer_p7b


if __name__ == "__main__":
    if g.SELFTEST:
        import tempfile
        from ab.gpt.act.alter.web_alter import load_rows
        st = g.pop_arg("--set")
        rows = load_rows(st, "img-classification", "cifar-10")
        row = rows[0] if isinstance(rows, list) else rows.iloc[0]
        work = Path(tempfile.mkdtemp(prefix="p9_selftest_"))
        for f in g.SELFTEST.split(","):
            r = smoke_p5(Path(f).expanduser().read_text(), row, work / Path(f).stem, 600)
            print(f"[p13 selftest {ARM}] {Path(f).name}: " + json.dumps(
                {k: v for k, v in r.items() if k in ("ok", "error", "params", "jacc_record", "band_record",
                                                      "max_sim_dataset", "max_sim_name")})[:400], flush=True)
        raise SystemExit(0)
    print(f"[p13] arm {ARM}; weakness analysis {'IN' if ARM == 'W' else 'NOT in'} the prompt; thinking off; "
          f"training functions restored instead of rejected; no similarity gate", flush=True)
    ef.main()
