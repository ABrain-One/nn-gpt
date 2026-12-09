"""P5 generation: essential architectural change, forced vs plain (protocol P5_protocol.md; Dr. Ignatov, 1 Dec 2026).
= p2_gen.py (P2, md5 2912d85b) with these changes:
- --arm plain: P2's designer prompt unchanged. --arm forced: the prompt demands an ESSENTIAL architectural change (new
  backbone family or combination, new fusion topology, new block types, ideas carried over from other networks or
  from the LLM's own knowledge), to be given even if the LLM does not believe it raises accuracy; if it cannot make
  one, it answers with an empty <nn></nn> block (counted as declined, not repaired, not trained).
- forced only: essential-change gate after the P2 checks: code similarity to the model to improve (NN Dataset's
  measure, p5_sim.py: exact Jaccard of 7-token shingles) must be below 0.60 (the dataset's very_low bands); else the
  design fails its check (with the usual 2 repairs). plain: the similarity is measured, not gated.
- Both arms: Qwen thinking ON for the first answer of each proposal (repairs without thinking); the reasoning is saved
  in transcript.json ("reasoning") so the chain of thought can be analysed.
- Everything else as P2: training fixed to the record's (protected check), record's settings (p2_prm.py), size limit
  30,207,483, one-pass check, MinHash <= 0.90 to dataset, record, parents and earlier designs of the round.
"""
import json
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
THINK_ON = _arg("--think") == "1"  # Amendment 1: 0 for the design runs, 1 only in the chain-of-thought probe
assert ARM in ("plain", "forced"), ARM
SIM_ESSENTIAL = 0.60
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.home() / "p2"))
import p5_sim  # noqa: E402
import p2_gen as g  # noqa: E402  (installs P2's prompts and checks into edit_fewshot)

ef = g.ef
from ab.gpt.util.Const import new_nn_file, new_out_file  # noqa: E402
from ab.gpt.util.knowledge.exp2 import delta_alter as d2  # noqa: E402
from ab.gpt.util.knowledge.exp3 import edit_alter as ea  # noqa: E402
from ab.gpt.act.alter.web_alter import family  # noqa: E402

FORCED_SYSTEM = """You are a neural-architecture designer. You are given the strongest CIFAR-10 image classifiers of a \
large dataset of trained networks. They are built on torchvision backbones with ImageNet-pretrained weights and are \
fine-tuned on CIFAR-10 for exactly one epoch; you see their size and their accuracy after that one epoch, and the \
model to improve. The TRAINING IS FIXED: every design is trained with exactly the supported_hyperparameters, \
train_setup and learn functions of the model to improve (SGD with momentum 0.9 at a constant learning rate 0.01 for \
all parameters, gradient clipping 3.0, batch 32, 256 x 256 inputs with random flips, one epoch). Keep these three \
functions exactly as they are, character for character, and keep every helper they use.

Your task is an ESSENTIALLY NEW ARCHITECTURE, not a small modification. Small changes (another head, another \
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

Rules: class Net with the constructor Net(in_shape, out_shape, prm, device); at most 30,000,000 parameters in total \
(the model to improve has 20.1M). Use only PyTorch and torchvision; pretrained weights only from torchvision with \
weights="DEFAULT" (ImageNet); no other downloads, no other data. Define or import every name you use. Do not \
hard-code the input resolution; derive what you need from the input tensor. Designs that are too similar to an \
existing model, to the model to improve or to your earlier designs are rejected.

Return the complete file in a single <nn> block, then one short <reason> block: what is essentially new, what you \
took from which model or idea, and why. Begin your answer with <nn> and write no prose before it."""

FORCED_REPAIR = """Your model below does not meet a requirement.

<nn>
@CODE@
</nn>

Problem: @ERR@
@WHERE@
Fix the problem. Return the complete corrected file in a single <nn> block and a short <reason> block. Keep \
supported_hyperparameters, train_setup and learn exactly as in the model to improve. Never delete or weaken error \
checks and never disable parts of the model. The design must stay an essentially new architecture; if you cannot \
make one, answer only with <nn></nn>."""

if ARM == "forced":
    ef.SYSTEM, ef.REPAIR = FORCED_SYSTEM, FORCED_REPAIR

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
    if ARM == "forced" and res.get("ok") and j >= SIM_ESSENTIAL:
        return {**res, "ok": False, "error": f"the design is not an essential change: its code similarity to the "
                                             f"model to improve is {j:.2f} (an essential change needs below "
                                             f"{SIM_ESSENTIAL:.2f}). Make an essentially new architecture, or answer "
                                             f"only with <nn></nn>."}
    return res


ef.smoke = smoke_p5


def run_job(backend, job, out_dir, idx, a, pool):
    """edit_fewshot.run_job (5f5bd76e) with: thinking on the first answer, reasoning saved, empty <nn> = declined."""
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

if __name__ == "__main__":
    if g.SELFTEST:
        import tempfile
        from ab.gpt.act.alter.web_alter import load_rows
        st = g.pop_arg("--set")
        rows = load_rows(st, "img-classification", "cifar-10")
        row = rows[0] if isinstance(rows, list) else rows.iloc[0]
        work = Path(tempfile.mkdtemp(prefix="p5_selftest_"))
        for f in g.SELFTEST.split(","):
            r = smoke_p5(Path(f).expanduser().read_text(), row, work / Path(f).stem, 600)
            print(f"[p5 selftest {ARM}] {Path(f).name}: " + json.dumps(
                {k: v for k, v in r.items() if k in ("ok", "error", "params", "jacc_record", "band_record",
                                                      "max_sim_dataset", "max_sim_name")})[:400], flush=True)
        raise SystemExit(0)
    print(f"[p5] arm {ARM}; thinking {'on (first answer)' if THINK_ON else 'off'}; essential gate "
          f"{'< %.2f' % SIM_ESSENTIAL if ARM == 'forced' else 'measured only'}", flush=True)
    ef.main()
