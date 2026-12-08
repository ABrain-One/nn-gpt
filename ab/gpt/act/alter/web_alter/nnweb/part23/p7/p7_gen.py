"""P7 generation: similarity ladder (protocol P7_protocol.md; Dr. Ignatov, 4 Dec 2026, direction 1: relationship between
the similarity of generated networks and their average and maximum accuracy). = p5_gen.py (ad2bdc47) with:
- --band L1|L2|L3|L4: the design must have a code similarity to the record (NN Dataset measure, p5_sim.py) inside the
  band: L1 [0.60, 0.85), L2 [0.40, 0.60), L3 [0.25, 0.40), L4 [0.00, 0.25). Two-sided gate after the P2 checks; the
  error tells the LLM whether its design is too similar or too different (2 repairs as usual).
- one prompt for all bands; only the requested size of change (BAND_TEXT) differs. No decline option. Thinking off.
- Everything else as P5: training fixed to the record's, record's settings, <= 30,207,483 parameters, one-pass check,
  MinHash <= 0.90 to dataset, record, parents and earlier designs of the round.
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


ARM = _arg("--band")
BANDS = {"L1": (0.60, 0.85), "L2": (0.40, 0.60), "L3": (0.25, 0.40), "L4": (0.00, 0.25)}
LO, HI = BANDS[ARM]
THINK_ON = False
BAND_TEXT = {
    "L1": "a MODERATE change: keep the backbones and the overall structure of the model to improve, and change some of "
          "its components (for example the fusion head, the pooling, or one added block)",
    "L2": "a SUBSTANTIAL change: keep the main idea of the model to improve, but redesign major parts (for example the "
          "fusion topology, which backbone features are used, or new blocks)",
    "L3": "an ESSENTIAL change: a new combination of backbones or a new topology (for example multi-scale features, "
          "attention or gating over features, a feature pyramid), sharing little with the model to improve",
    "L4": "a RADICAL change: an architecture that shares almost nothing with the model to improve apart from the fixed "
          "training functions (other backbones, other structure, other blocks)"}[ARM]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.home() / "p2"))
import p5_sim  # noqa: E402
import p2_gen as g  # noqa: E402  (installs P2's prompts and checks into edit_fewshot)

ef = g.ef
from ab.gpt.util.Const import new_nn_file, new_out_file  # noqa: E402
from ab.gpt.util.knowledge.exp2 import delta_alter as d2  # noqa: E402
from ab.gpt.util.knowledge.exp3 import edit_alter as ea  # noqa: E402
from ab.gpt.act.alter.web_alter import family  # noqa: E402

LADDER_SYSTEM = """You are a neural-architecture designer. You are given the strongest CIFAR-10 image classifiers of a \
large dataset of trained networks. They are built on torchvision backbones with ImageNet-pretrained weights and are \
fine-tuned on CIFAR-10 for exactly one epoch; you see their size and their accuracy after that one epoch, and the \
model to improve. The TRAINING IS FIXED: every design is trained with exactly the supported_hyperparameters, \
train_setup and learn functions of the model to improve (SGD with momentum 0.9 at a constant learning rate 0.01 for \
all parameters, gradient clipping 3.0, batch 32, 256 x 256 inputs with random flips, one epoch). Keep these three \
functions exactly as they are, character for character, and keep every helper they use.

Your task: design an architecture that beats the model to improve after exactly one epoch with the fixed training, \
by making @BAND@. The size of the change is measured automatically as the code similarity to the model to improve \
and must lie between @LO@ and @HI@; designs outside this range are rejected. Within this size of change, make your \
best design for accuracy, and combine ideas from the strong models and from your own knowledge where that helps. \
First analyse the strong models and the model to improve, then design.

Rules: class Net with the constructor Net(in_shape, out_shape, prm, device); at most 30,000,000 parameters in total \
(the model to improve has 20.1M). Use only PyTorch and torchvision; pretrained weights only from torchvision with \
weights="DEFAULT" (ImageNet); no other downloads, no other data. Define or import every name you use. Do not \
hard-code the input resolution; derive what you need from the input tensor. Designs that are too similar to an \
existing model, to the model to improve or to your earlier designs are rejected.

Return the complete file in a single <nn> block, then one short <reason> block: what you changed, what you took from \
which model or idea, and why it should raise the accuracy. Begin your answer with <nn> and write no prose before it."""

LADDER_REPAIR = """Your model below does not meet a requirement.

<nn>
@CODE@
</nn>

Problem: @ERR@
@WHERE@
Fix the problem. Return the complete corrected file in a single <nn> block and a short <reason> block. Keep \
supported_hyperparameters, train_setup and learn exactly as in the model to improve. Never delete or weaken error \
checks and never disable parts of the model. The size of the change must stay between @LO@ and @HI@ (code \
similarity to the model to improve)."""

_fill = {"@BAND@": BAND_TEXT, "@LO@": f"{LO:.2f}", "@HI@": f"{HI:.2f}"}
for _k, _v in _fill.items():
    LADDER_SYSTEM = LADDER_SYSTEM.replace(_k, _v)
    LADDER_REPAIR = LADDER_REPAIR.replace(_k, _v)
ef.SYSTEM, ef.REPAIR = LADDER_SYSTEM, LADDER_REPAIR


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
    if res.get("ok") and not (LO <= j < HI):
        how = "too similar to" if j >= HI else "too different from"
        return {**res, "ok": False, "error": f"the design is {how} the model to improve: its code similarity is {j:.2f}, "
                                             f"but it must be between {LO:.2f} and {HI:.2f}. Make {BAND_TEXT}."}
    return res


ef.smoke = smoke_p5


def run_job(backend, job, out_dir, idx, a, pool):
    """edit_fewshot.run_job (5f5bd76e) as in P5 (thinking off)."""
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
        work = Path(tempfile.mkdtemp(prefix="p7_selftest_"))
        for f in g.SELFTEST.split(","):
            r = smoke_p5(Path(f).expanduser().read_text(), row, work / Path(f).stem, 600)
            print(f"[p7 selftest {ARM}] {Path(f).name}: " + json.dumps(
                {k: v for k, v in r.items() if k in ("ok", "error", "params", "jacc_record", "band_record",
                                                      "max_sim_dataset", "max_sim_name")})[:400], flush=True)
        raise SystemExit(0)
    print(f"[p7] band {ARM} [{LO:.2f}, {HI:.2f}); thinking off", flush=True)
    ef.main()
