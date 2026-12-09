"""Experiment 5: edit-based generation with few-shot diffs (advisor's qwen3_5_9B_edit_improve idea) and, optionally,
verified knowledge -- for a stronger LLM (Qwen3.6-27B), without fine-tuning.

Separate from Exp 1-4: new module, own output folder; Exp 3 code is imported read-only (smoke test, backend).

One generation per job (no planning stage):
  prompt = baseline code + its LEMUR accuracy + up to 2 few-shot examples (other LEMUR models of the same family,
           written as <edit> blocks against the baseline, one that measured better and one worse, chosen the same way
           in both arms) + [arm "knowledge" only] one verified change for this network.
  answer = <edit><find>..</find><with>..</with></edit> blocks (or a whole <nn> file when that is shorter), parsed and
           applied with the lab's ab.gpt.util.data.code_edit (first alternative only).
Then the Exp 3 smoke test (build + 2 real batches); on failure up to 2 repairs, each a fresh short conversation
(system + the failing file + the error), so long networks stay inside the context window.
Protected functions (supported_hyperparameters, train_setup, learn) must stay unchanged; hyperparameters and the
input transform are fixed by the protocol (no <hp>/<tr> blocks).
Thinking is switched off per request (chat_template_kwargs enable_thinking=False), for prompt counting and generation.

Usage (from the exp5 worktree, nn-gpt venv):
  python -m ab.gpt.util.knowledge.exp5.edit_fewshot --set SET.csv --vllm_url http://127.0.0.1:8001/v1 \
      --samples 5 --seed 7000 --out ~/exp5_runs --name q_diffs [--extra_info notes.json --name q_diffs_know]
  --dry_run: build every prompt, print the few-shot counts and prompt sizes, call no LLM.
"""
import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from ab.gpt.act.alter.web_alter import build_jobs, family, load_rows
from ab.gpt.util.Const import new_nn_file, new_out_file
from ab.gpt.util.data.code_edit import apply_edit_sets, parse_edits, parse_full, render_edits, validate_model
from ab.gpt.util.knowledge.exp2 import delta_alter as d2
from ab.gpt.util.knowledge.exp3 import edit_alter as ea

REPO = Path(__file__).resolve().parents[5]
PROTECTED = ("supported_hyperparameters", "train_setup", "learn")
FORBIDDEN_OUT = ("web_alter_runs", "/oracle", "exp3_")

SYSTEM = """You are an expert PyTorch neural network architect. You are given one model for CIFAR-10 image \
classification and its measured accuracy; return a better one. The model will be trained for exactly @EPOCHS@ \
epochs and then tested, so favour fast early convergence. The goal is the highest accuracy you can reach: matching \
the baseline is not enough.

Do not rewrite the file. Return the smallest set of edits that makes it better, as <edit> blocks:

<edit>
<find>
the exact lines to replace, copied character for character from the file
</find>
<with>
the lines to put there instead
</with>
</edit>

Each <find> block must appear exactly once in the file, so include a line or two of surrounding context when the \
lines alone would be ambiguous. If your change would touch most of the file, return the whole new file in a single \
<nn> block instead; use whichever is shorter.

Rules: change only the architecture (layers, blocks, forward pass). Keep class Net, supported_hyperparameters, \
train_setup and learn exactly as they are. Hyperparameters and the input pipeline are fixed; use only names the file \
already reads from prm. Use only PyTorch and torchvision, no pretrained weights. Define or import every name you use. \
Never hard-code the input resolution.

Give one short <reason> block after your edits. Begin your answer with <edit> or <nn> and write no prose before them."""

USER = """Baseline model, accuracy @ACC@ (LEMUR, after 1 epoch of training).

<nn>
@CODE@
</nn>
@EXAMPLES@@KNOW@
Return edits that make this model more accurate after @EPOCHS@ epochs of training."""

EXAMPLES_HEAD = ("\nRelated models (same family or similar architecture), written as edits to the baseline above, with the accuracy each "
                 "one measured in LEMUR (1 epoch) and whether that is better or worse than the baseline:\n\n")
KNOW_HEAD = ("\nVERIFIED CHANGE: the change below was tested on this network and is known to improve accuracy after "
             "short training. Apply it if you find no better change:\n")

REPAIR = """The model below (your edited version) fails when it is built and trained on 2 batches:

<nn>
@CODE@
</nn>

Error: @ERR@
@WHERE@
Return <edit> blocks against THIS file, exactly as shown, that fix the CAUSE of the error. Never delete or weaken \
error checks and never disable parts of the model; if one of your changes caused the error, adjust or undo it. \
Keep supported_hyperparameters, train_setup and learn unchanged."""


class QwenBackend(ea.Backend):
    """Exp 3 backend with thinking switched off in every request (Qwen3.x reasons by default)."""
    KW = {"chat_template_kwargs": {"enable_thinking": False}}

    def count(self, msgs):
        try:
            return int(ea._http(self.root + "/tokenize", {"model": self.model, "messages": msgs, **self.KW})["count"])
        except Exception:
            self.exact_count = False
            return sum(len(m["content"]) for m in msgs) // 3 + 16 * len(msgs)

    def generate(self, msgs, seed):
        n_in = self.count(msgs)
        max_out = min(self.a.max_new_tokens, self.ctx - n_in - self.a.ctx_margin)
        if max_out < self.a.min_new_tokens:
            raise ea.ContextFull(f"context full: prompt {n_in} tokens, only {max_out} left for the answer")
        body = dict(model=self.model, messages=msgs, max_tokens=max_out, temperature=self.a.temperature,
                    top_p=self.a.top_p, top_k=self.a.top_k, seed=seed, **self.KW)
        r = ea._http(self.base + "/chat/completions", body, timeout=self.a.timeout)
        c = r["choices"][0]
        return c["message"]["content"] or "", c.get("finish_reason"), n_in, max_out


def fill(t, **kw):
    for k, v in kw.items():
        t = t.replace(f"@{k}@", str(v))
    return t


def protected_dump(code):
    """ast dump of the protected methods of class Net (None if the file does not parse)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in PROTECTED:
            out.setdefault(node.name, ast.dump(node, include_attributes=False))
    return out


def lemur_pool(task, dataset):
    """All LEMUR models with an epoch-1 accuracy, grouped by family: {family: [(nn, code, acc), ...]}."""
    import ab.nn.api as api
    d = api.data(only_best_accuracy=True, task=task, dataset=dataset)
    if "epoch" in d.columns:
        d = d[d.epoch == 1]
    pool = {}
    for _, r in d.drop_duplicates("nn").iterrows():
        if r.get("nn_code") and r.get("accuracy") is not None:
            pool.setdefault(family(r["nn"]), []).append((r["nn"], r["nn_code"], float(r["accuracy"])))
    return pool


_BAND = {}


def band_neighbours(nn, size=40):
    """LEMUR's own architecture-similarity band (MinHash, band "high"), as in the advisor's edit_pairs; cached."""
    if nn not in _BAND:
        try:
            from ab.gpt.util.data.edit_pairs import load_band
            recs = load_band("img-classification", "cifar-10", "acc", 1, "high", size, anchor=nn)
            _BAND[nn] = [(r.nn, r.code, float(r.observed)) for r in recs]
        except Exception as e:  # noqa: BLE001
            print(f"[exp5] similarity band unavailable for {nn}: {type(e).__name__}: {e}"[:200], flush=True)
            _BAND[nn] = []
    return _BAND[nn]


def examples_for(row, pool, n=2, max_changed=60):
    """Few-shot examples for one baseline: up to n models, the strongest better and the weakest worse interleaved (the
    advisor's render_context order, his CONTEXT_EXAMPLES = 2), each written as an unambiguous edit of at most
    max_changed lines. Candidates: the same family first, then LEMUR's similarity band
    around the baseline. Deterministic, so both arms see the same examples."""
    base, acc = row["nn_code"], float(row["accuracy"])
    seen, cands = set(), []
    for c in pool.get(family(row["nn"]), []) + band_neighbours(row["nn"]):
        if c[0] != row["nn"] and c[1] != base and c[0] not in seen:
            seen.add(c[0])
            cands.append(c)
    better = sorted([c for c in cands if c[2] > acc], key=lambda c: -c[2])
    worse = sorted([c for c in cands if c[2] <= acc], key=lambda c: c[2])
    # as the advisor's edit_pairs.render_context: strongest better and weakest worse, interleaved, first n that render
    ordered = []
    for i in range(max(len(better), len(worse))):
        ordered += [lst[i] for lst in (better, worse) if i < len(lst)]
    picked, blocks = [], []
    for nn, code, a in ordered:
        if len(picked) >= n:
            break
        if d2.changed_lines(base, code) > max_changed:
            continue
        body = render_edits(base, code)
        if body is None:
            continue
        verdict = "better" if a > acc else "worse"
        blocks.append(f'<example measured="{a:.4f}" than_baseline="{verdict}">\n{body.strip()}\n</example>')
        picked.append(nn)
    return (EXAMPLES_HEAD + "\n".join(blocks) + "\n") if blocks else "", picked


def apply_answer(current, answer):
    """(new_code, error). Whole file if the answer gives one, else the first edit alternative."""
    full = parse_full(answer)
    if full:
        new = full
    else:
        edits = parse_edits(answer)
        if not edits or not any(s for s, _ in edits):
            return None, "no <edit> blocks with a <find> part were found"
        sets = apply_edit_sets(current, edits)
        if not sets:
            return None, "no <find> block matches the file exactly once"
        new, applied, skipped = sets[0]
        if skipped:
            return None, f"{skipped} of {applied + skipped} <find> blocks do not match the file exactly once"
    if new.strip() == current.strip():
        return None, "the edits change nothing"
    bad = validate_model(new)
    if bad:
        return None, bad
    if protected_dump(new) != protected_dump(current):
        return None, "supported_hyperparameters, train_setup or learn was changed; keep them exactly as they are"
    return new, None


def smoke(code, row, workdir, timeout):
    """Exp 2 smoke test on the GPU; if it runs out of GPU memory, run it again on the CPU.

    The Qwen server holds about 22 GB of the same 24 GB GPU, so a GPU OOM here says nothing about the model (on a free
    GPU the unchanged ShuffleNet needs 4.1 GB, VGG 2.7 GB). Without the fallback such a model would skip the check and
    lose its repair rounds. The CPU run is the same check (same smoke module, same batches), only on another device."""
    res = d2.smoke(code, row, workdir, timeout)
    if res.get("ok") or "out of memory" not in str(res.get("error", "")).lower():
        return res
    cpu = workdir.parent / (workdir.name + "_cpu")
    cpu.mkdir(parents=True, exist_ok=True)
    (cpu / "smoke_nn.py").write_text(code)
    row.to_pickle(cpu / "dataframe.df")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    try:
        p = subprocess.run([sys.executable, "-m", "ab.gpt.util.knowledge.exp2.smoke", str(cpu / "smoke_nn.py"),
                            str(cpu / "dataframe.df")], cwd=REPO, env=env, capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        return {**res, "cpu_fallback": "timeout"}
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("SMOKE_RESULT "):
            return {**json.loads(line[len("SMOKE_RESULT "):]), "cpu_fallback": True, "gpu_error": res["error"][:200]}
    return {**res, "cpu_fallback": "crash"}


def run_job(backend, job, out_dir, idx, a, pool):
    row, base = job["row"], job["row"]["nn_code"]
    rec = dict(B=idx, nn=row["nn"], fam=family(row["nn"]), sample=job["k"], seed=job["seed"],
               extra_info=bool(job["extra"]))
    examples, picked = examples_for(row, pool)
    know = (KNOW_HEAD + job["extra"].strip() + "\n") if job["extra"] else ""
    system = fill(SYSTEM, EPOCHS=a.target_epochs)
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": fill(USER, ACC=f"{float(row['accuracy']):.4f}", CODE=base, EXAMPLES=examples,
                                             KNOW=know, EPOCHS=a.target_epochs)}]
    work = out_dir / "work" / f"B{idx}"
    current, code, attempts, transcript = base, None, [], []
    t0 = time.time()
    for rnd in range(a.max_repairs + 1):
        try:
            out, finish, n_in, max_out = backend.generate(msgs, job["seed"] + 1000 * rnd)
        except Exception as e:
            attempts.append({"round": rnd, "stage": "llm", "error": f"{type(e).__name__}: {e}"[:300]})
            break
        transcript.append({"round": rnd, "user": msgs[-1]["content"], "answer": out, "finish": finish,
                           "prompt_tokens": n_in, "max_tokens": max_out})
        new, err = apply_answer(current, out)
        if not new:
            cut = finish == "length"
            attempts.append({"round": rnd, "stage": "apply", "ok": False, "truncated": cut,
                             "error": "answer cut off at the output limit" if cut else err})
            msgs = [{"role": "system", "content": system},
                    {"role": "user", "content": fill(REPAIR, CODE=current, WHERE="",
                                                     ERR=f"your previous edits could not be applied: {err}")}]
            continue
        code = current = new
        res = smoke(code, row, work / f"r{rnd}", a.smoke_timeout)
        attempts.append({"round": rnd, "stage": "smoke", **res})
        if res.get("ok") or res.get("infra"):
            break
        where = f"Location: {res['where']}\n" if res.get("where") else ""
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": fill(REPAIR, CODE=current, ERR=res["error"], WHERE=where)}]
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
    rec.update(code=bool(code), rounds=len(transcript), examples=picked,
               apply_failures=sum(x["stage"] == "apply" for x in attempts),
               truncated=sum(bool(x.get("truncated")) for x in attempts),
               llm_errors=sum(x["stage"] == "llm" for x in attempts),
               finish=[t["finish"] for t in transcript], prompt_tokens=[t["prompt_tokens"] for t in transcript],
               smoke_first=smokes[0].get("ok") if smokes else None, smoke_last=smokes[-1].get("ok") if smokes else None,
               smoke_infra=any(x.get("infra") for x in smokes),
               changed_lines=d2.changed_lines(base, code) if code else None, seconds=round(time.time() - t0, 1))
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", required=True)
    p.add_argument("--extra_info", default=None, help="JSON {nn or family: verified change}; omit for arm 'diffs'")
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--seed", type=int, default=7000)
    p.add_argument("--target_epochs", type=int, default=2)
    p.add_argument("--max_repairs", type=int, default=2)
    p.add_argument("--smoke_timeout", type=float, default=300)
    p.add_argument("--vllm_url", default="http://127.0.0.1:8001/v1")
    p.add_argument("--vllm_model", default=None)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_new_tokens", type=int, default=4096)
    p.add_argument("--min_new_tokens", type=int, default=512)
    p.add_argument("--ctx", type=int, default=None)
    p.add_argument("--ctx_margin", type=int, default=64)
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--dataset", default="cifar-10")
    p.add_argument("--only", default=None)
    p.add_argument("--out", default=str(Path.home() / "exp5_runs"))
    p.add_argument("--name", required=True)
    p.add_argument("--dry_run", action="store_true")
    a = p.parse_args()

    out_dir = Path(a.out).expanduser() / a.name
    if any(f in str(out_dir.resolve()) for f in FORBIDDEN_OUT):
        sys.exit(f"[exp5] refusing to write into an earlier experiment's folder: {out_dir}")
    extra = json.load(open(Path(a.extra_info).expanduser())) if a.extra_info else {}
    arm = "diffs_knowledge" if a.extra_info else "diffs"
    rows = load_rows(a.set, "img-classification", a.dataset)
    jobs = build_jobs(rows, a.samples, a.seed, extra)
    if a.only:
        keep = set(a.only.split(","))
        jobs = [j for j in jobs if j["row"]["nn"] in keep or family(j["row"]["nn"]) in keep]
    pool = lemur_pool("img-classification", a.dataset)

    if a.dry_run:
        print(f"[exp5 dry run] {arm}: {len(jobs)} jobs; LEMUR families {len(pool)}")
        seen = set()
        for j in jobs:
            r = j["row"]
            if r["nn"] in seen:
                continue
            seen.add(r["nn"])
            ex, picked = examples_for(r, pool)
            text = fill(SYSTEM, EPOCHS=a.target_epochs) + fill(USER, ACC=r["accuracy"], CODE=r["nn_code"],
                                                              EXAMPLES=ex, KNOW=j["extra"], EPOCHS=a.target_epochs)
            print(f"  {r['nn'][:30]:30s} family models {len(pool.get(family(r['nn']), [])):4d} | examples "
                  f"{len(picked)} | prompt ~{len(text) // 3:5d} tokens | note {'yes' if j['extra'] else 'no'}")
        return

    backend = QwenBackend(a.vllm_url, a.vllm_model, a)
    if out_dir.exists():
        sys.exit(f"[exp5] {out_dir} exists -- choose another --name")
    out_dir.mkdir(parents=True)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        commit = "unknown"
    prompts_md5 = hashlib.md5((SYSTEM + USER + EXAMPLES_HEAD + KNOW_HEAD + REPAIR).encode()).hexdigest()
    meta = dict(vars(a), experiment="exp5-edit-fewshot", condition=arm, backend=backend.name, nn_gpt_commit=commit,
                nn_dataset=version("nn-dataset"), prompts_md5=prompts_md5, jobs=len(jobs),
                networks=len({j["row"]["nn"] for j in jobs}), started=datetime.now().isoformat(timespec="seconds"))
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[exp5] {arm}: {len(jobs)} jobs, {meta['networks']} networks, {backend.name} -> {out_dir}", flush=True)
    n = {"code": 0, "smoke_ok": 0}
    with open(out_dir / "results.jsonl", "w") as log, ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_job, backend, j, out_dir, i, a, pool) for i, j in enumerate(jobs)]
        for done, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            log.write(json.dumps(r) + "\n")
            log.flush()
            n["code"] += r["code"]
            n["smoke_ok"] += bool(r["smoke_last"])
            print(f"[{done}/{len(jobs)}] B{r['B']} {r['nn'][:24]:24s} code={r['code']} rounds={r['rounds']} "
                  f"examples={len(r['examples'])} smoke first={r['smoke_first']} last={r['smoke_last']} "
                  f"changed={r['changed_lines']} tokens={r['prompt_tokens']} {r['seconds']}s", flush=True)
    print(f"[exp5] done: {len(jobs)} jobs | code {n['code']} | smoke OK {n['smoke_ok']} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
