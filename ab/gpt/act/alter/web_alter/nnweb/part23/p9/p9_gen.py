"""P9 generation: combining ideas from different networks (protocol P9_protocol.md; Dr. Ignatov, 4 and 6 Dec 2026).
= p5_gen.py (ad2bdc47) with:
- --arm C|S, --pool POOL.json (p9_pool.py). Every proposal gets two DONOR networks from different families of the pool,
  drawn from its seed (random.Random(seed).sample(pool, 2)), so both arms see the same donor pair for the same seed.
  C: the prompt asks to combine at least one key idea from each donor with the model to improve and to name them.
  S (control): the same donors are shown, the prompt only asks to improve the model.
- the record's training functions are restored when an answer changes them (as p7b_gen.py, P7 Amendment 2).
- No similarity gate beyond P2's checks. Thinking off. Everything else as P5/P7.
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
assert ARM in ("C", "S"), ARM
POOL = json.loads(open(Path(_arg("--pool")).expanduser()).read())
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

COMMON = """You are a neural-architecture designer. You are given the strongest CIFAR-10 image classifiers of a \
large dataset of trained networks. They are built on torchvision backbones with ImageNet-pretrained weights and are \
fine-tuned on CIFAR-10 for exactly one epoch; you see their size and their accuracy after that one epoch, and the \
model to improve. You are also given two DONOR networks from other families of the same dataset (DONOR A and DONOR B), \
with their accuracy after one epoch. The TRAINING IS FIXED: every design is trained with exactly the \
supported_hyperparameters, train_setup and learn functions of the model to improve (SGD with momentum 0.9 at a \
constant learning rate 0.01 for all parameters, gradient clipping 3.0, batch 32, 256 x 256 inputs with random flips, \
one epoch). Keep these three functions exactly as they are, character for character, and keep every helper they use.

"""

TASK_C = """Your task: design a NEW architecture that beats the model to improve after exactly one epoch with the \
fixed training, by COMBINING IDEAS FROM DIFFERENT NETWORKS. Take at least one key structural idea from DONOR A and at \
least one from DONOR B (for example a block type, a connection pattern, a way of fusing or pooling features, an \
attention or gating mechanism) and integrate them with the model to improve into one coherent architecture. The \
donors may be weaker or built differently; take their ideas, not their weights or their training. Then analyse and \
design.

"""

TASK_S = """Your task: design a NEW architecture that beats the model to improve after exactly one epoch with the \
fixed training. First analyse the strong models and the model to improve, then design.

"""

RULES = """Rules: class Net with the constructor Net(in_shape, out_shape, prm, device); at most 30,000,000 parameters \
in total (the model to improve has 20.1M). Use only PyTorch and torchvision; pretrained weights only from torchvision \
with weights="DEFAULT" (ImageNet); no other downloads, no other data. Define or import every name you use. Do not \
hard-code the input resolution; derive what you need from the input tensor. Designs that are too similar to an \
existing model, to the model to improve or to your earlier designs are rejected.

"""

RET_C = """Return the complete file in a single <nn> block, then one short <reason> block that names (1) the idea \
taken from DONOR A, (2) the idea taken from DONOR B, and (3) why the combination should raise the accuracy. Begin your \
answer with <nn> and write no prose before it."""

RET_S = """Return the complete file in a single <nn> block, then one short <reason> block: what you changed, what you \
took from which model, and why it should raise the accuracy. Begin your answer with <nn> and write no prose before it."""

P9_SYSTEM = COMMON + (TASK_C if ARM == "C" else TASK_S) + RULES + (RET_C if ARM == "C" else RET_S)

P9_REPAIR = """Your model below does not meet a requirement.

<nn>
@CODE@
</nn>

Problem: @ERR@
@WHERE@
Fix the problem. Return the complete corrected file in a single <nn> block and a short <reason> block. Keep \
supported_hyperparameters, train_setup and learn exactly as in the model to improve. Never delete or weaken error \
checks and never disable parts of the model.""" + (" Keep the ideas you combined from DONOR A and DONOR B." if ARM == "C" else "")

ef.SYSTEM, ef.REPAIR = P9_SYSTEM, P9_REPAIR


def donors_for(seed):
    a, b = random.Random(seed).sample(POOL, 2)
    txt = ""
    for lab, d in (("A", a), ("B", b)):
        txt += (f"\n### DONOR {lab} (family {d['family']}): {d['acc'] * 100:.2f}% after 1 epoch\n<nn>\n"
                f"{d['code']}\n</nn>\n")
    return txt, a["family"], b["family"]


_orig_build_jobs = ef.build_jobs


def build_jobs_p9(rows, samples, seed, extra):
    jobs = _orig_build_jobs(rows, samples, seed, extra)
    for j in jobs:
        txt, fa, fb = donors_for(j["seed"])
        j["extra"] = (j["extra"] or "") + "\nDONOR NETWORKS from other families of the dataset:\n" + txt
        j["donors"] = [fa, fb]
    return jobs


ef.build_jobs = build_jobs_p9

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
    j = p5_sim.jaccard(g.BASE_CODE, code)
    res["jacc_record"], res["band_record"] = round(j, 4), p5_sim.band(j)
    return res


ef.smoke = smoke_p5


def run_job(backend, job, out_dir, idx, a, pool):
    """edit_fewshot.run_job (5f5bd76e) as in P5 (thinking off); the donors of the job are recorded."""
    row, base = job["row"], job["row"]["nn_code"]
    rec = dict(B=idx, nn=row["nn"], fam=family(row["nn"]), sample=job["k"], seed=job["seed"], arm=ARM, donors=job.get("donors"),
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


def apply_answer_p7b(current, answer):
    new, err = _orig_apply(current, answer)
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
        print(f"[p7b] training functions restored to the record's (#{RESTORED['n']})", flush=True)
        return fixed, None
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
            print(f"[p9 selftest {ARM}] {Path(f).name}: " + json.dumps(
                {k: v for k, v in r.items() if k in ("ok", "error", "params", "jacc_record", "band_record",
                                                      "max_sim_dataset", "max_sim_name")})[:400], flush=True)
        raise SystemExit(0)
    print(f"[p9] arm {ARM}; pool {len(POOL)} donors; thinking off; training functions restored instead of rejected",
          flush=True)
    ef.main()
