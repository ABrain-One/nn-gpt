"""E13b version of retrain_exp.py (f6d9bd05). Changes, logging only, training unchanged: (1) default --chunk 1, so
that each Eval call trains exactly one model; (2) after each call, the fresh ~/nn-gpt/out/training_summary.json
(LEMUR's per-epoch history, overwritten by every training) is copied into that model's folder; a failed copy is
logged and never stops the run. Everything else is as in retrain_exp.py.

Re-train finished alter runs for N epochs on this machine (read-only on the sources; nothing is generated).

For each source run: copies the model folders of the selected samples (only new_nn.py, dataframe.df, original_*.py;
no results), the matching results.jsonl lines (jobs without code stay in the count as failures), stage1/ and failed/
entries, and run_meta.json (jobs = selected jobs, train_epochs = N) into OUT/<name>. Optionally also copies a run of
unchanged originals (--originals RUN) into OUT/originals. Then trains everything for N epochs (Eval
--nn_train_epochs N), INTERLEAVED: one chunk of each run in turn (base, web, originals, base, ...), so that all
conditions are trained in the same session under the same conditions. Reason (22 Oct): the same 19 models trained
twice on .56 on two days differed systematically (16 of 19 lower the second time, mean 1.7 points), so conditions
trained one after another can differ by a session effect of that size. Resumable: run the same command again
(copies are not redone; folders with a result are skipped; a folder without result after 2 attempts gets error.txt).
Options --sample_from F --samples N (samples F..N-1) and --only A,B (networks) select a part, e.g. held-out samples.
Usage (from ~/nn-gpt, venv active):
  python ~/thesis_evidence/retrain_exp.py --out ~/exp3_e2 --epochs 2 --samples 5 \
      --run base=~/web_alter_runs_exp3/staged_base_final --run web_v1=~/web_alter_runs_exp3/staged_web_final \
      --originals ~/exp3_originals_56
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

KEEP = ("new_nn.py", "dataframe.df")


def copy_folder(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and (f.name in KEEP or (f.name.startswith("original_") and f.suffix == ".py")):
            shutil.copy2(f, dst / f.name)


def copy_run(src, dst, samples, epochs, sample_from=0, only=None):
    if (dst / "run_meta.json").exists():
        return None  # already copied: resume
    rows = [json.loads(line) for line in (src / "results.jsonl").read_text().splitlines() if line.strip()]
    rows = [r for r in rows if samples is None or r.get("sample") is None or sample_from <= int(r["sample"]) < samples]
    if only:
        rows = [r for r in rows if r["nn"].split("-")[0] in only]
    for r in rows:
        b = f"B{r['B']}"
        if r.get("code") and (src / "synth_nn" / b).is_dir():
            copy_folder(src / "synth_nn" / b, dst / "synth_nn" / b)
        elif (src / "failed" / b).is_dir():
            shutil.copytree(src / "failed" / b, dst / "failed" / b, dirs_exist_ok=True)
        if (src / "stage1" / f"{b}.json").is_file():
            (dst / "stage1").mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / "stage1" / f"{b}.json", dst / "stage1" / f"{b}.json")
    (dst / "synth_nn").mkdir(parents=True, exist_ok=True)
    (dst / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    meta = json.loads((src / "run_meta.json").read_text())
    meta.update(jobs=len(rows), train_epochs=epochs, retrained_from=str(src), samples_used=samples,
                sample_from=sample_from, only=sorted(only) if only else None)
    (dst / "run_meta.json").write_text(json.dumps(meta, indent=1))
    return len(rows)


def keep_summary(chunk, t0, run):
    """Copy LEMUR's per-epoch history of the training that just ended into its model folder (logging only)."""
    try:
        src = Path.cwd() / "out" / "training_summary.json"
        if len(chunk) != 1:
            print(f"keep_summary: chunk of {len(chunk)} models, per-epoch history not kept", flush=True)
        elif src.is_file() and src.stat().st_mtime >= t0:
            n = 1 + len(list(chunk[0].glob("training_summary*.json")))
            shutil.copy2(src, chunk[0] / ("training_summary.json" if n == 1 else f"training_summary_attempt{n}.json"))
        else:
            print(f"keep_summary: no fresh training_summary.json for {chunk[0].name} in {run.name}", flush=True)
    except Exception as e:  # never stop the run over logging
        print(f"keep_summary: copy failed for {run.name}: {type(e).__name__}: {e}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--run", action="append", required=True, help="name=SOURCE_RUN_DIR (repeatable)")
    p.add_argument("--originals", default=None)
    p.add_argument("--samples", type=int, default=None, help="use samples 0..N-1 of each run (default: all)")
    p.add_argument("--sample_from", type=int, default=0, help="with --samples N: use samples FROM..N-1 instead")
    p.add_argument("--only", default=None, help="comma-separated network names (default: all)")
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--chunk", type=int, default=1)
    p.add_argument("--wait_gpu_mib", type=int, default=8000)
    a = p.parse_args()
    out = Path(a.out).expanduser()
    if "web_alter_runs" in str(out.resolve()):
        sys.exit("refusing to write into an experiment folder")
    dsts = []
    pairs = [x.split("=", 1) for x in a.run] + ([["originals", a.originals]] if a.originals else [])
    for name, src in pairs:
        src, dst = Path(src).expanduser(), out / name
        only = set(a.only.split(",")) if a.only else None
        n = copy_run(src, dst, None if name == "originals" else a.samples, a.epochs,
                     0 if name == "originals" else a.sample_from, only)
        print(f"{name}: {'resumed' if n is None else f'{n} jobs copied'} -> {dst}", flush=True)
        dsts.append(str(dst))

    sys.path.insert(0, str(Path.cwd()))
    from ab.gpt.util.knowledge import run_eval_chunks as rec
    runs = [Path(d) for d in dsts]
    attempts = {}
    while True:  # round-robin: one chunk of each run per round
        did = False
        for run in runs:
            todo = sorted((d for d in (run / "synth_nn").glob("B*") if d.is_dir() and not rec.has_result(d)),
                          key=lambda d: int(d.name[1:]))
            for d in [d for d in todo if attempts.get(d, 0) >= 2]:
                (d / "error.txt").write_text("EvalNoResultError: no result after 2 Eval attempts\n")
            todo = [d for d in todo if attempts.get(d, 0) < 2]
            if not todo:
                continue
            did = True
            if a.wait_gpu_mib:
                rec.wait_for_gpu(run, a.wait_gpu_mib)
            chunk = todo[:a.chunk]
            cdir = run / "_eval_chunk"
            shutil.rmtree(cdir, ignore_errors=True)  # removes only the symlinks
            cdir.mkdir()
            for d in chunk:
                (cdir / d.name).symlink_to(d.resolve())
                attempts[d] = attempts.get(d, 0) + 1
            rec.log(f"{run.name}: evaluating {', '.join(d.name for d in chunk)} ({len(todo)} without result)")
            t0 = time.time()
            with open(run / "eval.log", "a") as f:
                subprocess.run([sys.executable, "-u", "-m", "ab.gpt.act.eval.Eval", "--custom_synth_dir", str(cdir),
                                "--no-save_to_db", "--nn_train_epochs", str(a.epochs)], cwd=Path.cwd(), stdout=f,
                               stderr=subprocess.STDOUT)
            rec.log(f"{run.name}: chunk done, trained OK {sum((d / 'eval_info.json').exists() for d in chunk)}/{len(chunk)}")
            keep_summary(chunk, t0, run)
        if not did:
            break
    for run in runs:
        shutil.rmtree(run / "_eval_chunk", ignore_errors=True)
    print(f"retrain_e13b done ({a.epochs} epochs, interleaved, chunk {a.chunk}): {', '.join(r.name for r in runs)}", flush=True)


if __name__ == "__main__":
    main()
