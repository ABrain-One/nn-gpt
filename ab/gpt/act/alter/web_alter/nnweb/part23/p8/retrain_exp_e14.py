"""E14 trainer: retrain_exp_e13b.py (7d38dff3) for prepared run folders (no copying), with one addition: if a model
folder holds prm_override.json, its content is passed to Eval as --prm_json (lr, batch, momentum, transform).
Training is otherwise unchanged: chunk 1, interleaved round-robin over the runs in OUT/run_order.txt, 2 attempts per
folder, error.txt after that, per-epoch history kept (keep_summary). Refuses to start while E13b is running.

Usage (on .57, venv active, from ~/nn-gpt):
  python ~/e13/retrain_exp_e14.py --out ~/E14_gate1_record-vs-top5_1epoch --epochs 1
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path


def keep_summary(chunk, t0, run):
    try:
        src = Path.cwd() / "out" / "training_summary.json"
        if src.is_file() and src.stat().st_mtime >= t0:
            n = 1 + len(list(chunk[0].glob("training_summary*.json")))
            shutil.copy2(src, chunk[0] / ("training_summary.json" if n == 1 else f"training_summary_attempt{n}.json"))
        else:
            print(f"keep_summary: no fresh training_summary.json for {chunk[0].name} in {run.name}", flush=True)
    except Exception as e:
        print(f"keep_summary: copy failed for {run.name}: {type(e).__name__}: {e}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--wait_gpu_mib", type=int, default=8000)
    a = p.parse_args()
    if subprocess.run(["pgrep", "-f", "python /home/shah/e13/retrain_exp_e13[b]"], capture_output=True).stdout.strip():
        sys.exit("E13b is still running: refusing to start")
    out = Path(a.out).expanduser()
    runs = [out / n for n in (out / "run_order.txt").read_text().split()]
    sys.path.insert(0, str(Path.cwd()))
    from ab.gpt.util.knowledge import run_eval_chunks as rec
    attempts = {}
    while True:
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
            d = todo[0]
            cdir = run / "_eval_chunk"
            shutil.rmtree(cdir, ignore_errors=True)
            cdir.mkdir()
            (cdir / d.name).symlink_to(d.resolve())
            attempts[d] = attempts.get(d, 0) + 1
            cmd = [sys.executable, "-u", "-m", "ab.gpt.act.eval.Eval", "--custom_synth_dir", str(cdir),
                   "--no-save_to_db", "--nn_train_epochs", str(a.epochs)]
            ov = d / "prm_override.json"
            if ov.is_file():
                cmd += ["--prm_json", json.dumps(json.loads(ov.read_text()))]
            rec.log(f"{run.name}: evaluating {d.name} ({len(todo)} without result){' with prm_override' if ov.is_file() else ''}")
            t0 = time.time()
            with open(run / "eval.log", "a") as f:
                subprocess.run(cmd, cwd=Path.cwd(), stdout=f, stderr=subprocess.STDOUT)
            rec.log(f"{run.name}: done, trained OK {int((d / 'eval_info.json').exists())}/1")
            keep_summary([d], t0, run)
        if not did:
            break
    for run in runs:
        shutil.rmtree(run / "_eval_chunk", ignore_errors=True)
    print(f"retrain_e14 done ({a.epochs} epochs, interleaved, chunk 1): {', '.join(r.name for r in runs)}", flush=True)


if __name__ == "__main__":
    main()
