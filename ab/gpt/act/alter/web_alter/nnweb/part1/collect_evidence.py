"""Collect the evidence of all experiments on .57 into one package (read-only on the sources).

data/models.csv  one row per job: experiment, run (path inside the experiment), B, network, the job fields of
                 results.jsonl, whether code exists, trained accuracy and the other eval_results fields
                 (eval_info.json), md5 of new_nn.py and of the original. Run folders are folders with a
                 results.jsonl next to synth_nn/ or failed/; a synth_nn/ folder without results.jsonl (the lab's
                 standard pipeline layout, e.g. the baselines) gives one row per B folder found in it.
data/runs.csv    one row per run: jobs, jobs with an accuracy.
data/raw/<experiment>.tar.gz   every small text file outside the model folders (results.jsonl, run_meta.json,
                 candidates.json, details.jsonl, reports, manifests, inputs, set files; up to 2 MB each).
logs/<experiment>.tar.gz       every *.log and report.
code/<experiment>.tar.gz       per model folder: new_nn.py, original_*.py, attempts.json, transcript.json,
                 full_output.txt (the generated code and the LLM conversation).
Nothing is changed in the sources. Usage: python3 collect_evidence.py OUT_DIR"""
import csv
import hashlib
import json
import sys
import tarfile
from pathlib import Path

H = Path.home()
EXPERIMENTS = ["baselines_before-E1_sep-oct", "E1_llama70b_single-shot_web-vs-noweb",
               "E2_llama70b_edit-repair_web-vs-noweb", "E3_llama70b_two-stage_web-vs-noweb_27nets",
               "E4-E6_llama70b_verified-note-and-forced-change_13nets",
               "E7_qwen36_editfewshot_note-vs-nonote-vs-original_13nets", "E8_llama70b_forced-layout-vs-original_3dpn",
               "E9_qwen36_find-and-verify_noweb_27nets", "exp8_runs", "exp8_d", "exp8_v",
               "E10_qwen38_find-and-verify_noweb_27nets",
               "E11_qwen38_forced-block_web-vs-own-vs-original_10nets",
               "web-coverage_iterative-search_qwen38-reader_27nets"]
LABEL = {"exp8_runs": "E10_generation", "exp8_d": "E10_phase1_training", "exp8_v": "E10_phase2_training"}
CODE = ("new_nn.py", "attempts.json", "transcript.json", "full_output.txt")
TEXT = (".jsonl", ".json", ".csv", ".txt", ".md5", ".md")
SMALL = 2_000_000


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest() if p and p.exists() else ""


def model_row(exp, root, rel, b, nn, md, job):
    ev = {}
    if md and (md / "eval_info.json").exists():
        try:
            ev = json.loads((md / "eval_info.json").read_text()).get("eval_results", {}) or {}
        except Exception:
            ev = {}
    orig = next(iter(sorted(md.glob("original_*.py"))), None) if md else None
    row = dict(experiment=exp, run=str(rel), B=b, nn=nn, model_dir=str(md.relative_to(root)) if md else "",
               has_code=bool(md and (md / "new_nn.py").exists()), accuracy=ev.get("accuracy"),
               new_nn_md5=md5(md / "new_nn.py") if md else "", original=orig.name if orig else "",
               original_md5=md5(orig))
    for k, v in job.items():
        if k not in row and (isinstance(v, (str, int, float, bool)) or v is None):
            row.setdefault(f"job_{k}", v)
    for k, v in ev.items():
        if isinstance(v, (int, float, str, bool)):
            row.setdefault(f"eval_{k}", v)
    return row, orig


def add_code(tar, exp, root, md, orig):
    for f in list(CODE) + ([orig.name] if orig else []):
        p = md / f
        if p.exists() and p.stat().st_size <= SMALL:
            tar.add(p, arcname=f"{exp}/{md.relative_to(root)}/{f}")


def main(out):
    out = Path(out).expanduser()
    if out.exists():
        sys.exit(f"{out} exists")
    for sub in ("data/raw", "logs", "code"):
        (out / sub).mkdir(parents=True)
    rows, keys, run_rows = [], set(), []
    for name in EXPERIMENTS:
        root = H / name
        if not root.is_dir():
            continue
        exp = LABEL.get(name, name)
        n_exp, seen = 0, set()
        with tarfile.open(out / "code" / f"{exp}.tar.gz", "w:gz") as code_tar:
            for res in sorted(root.rglob("results.jsonl")):
                d = res.parent
                if not ((d / "synth_nn").is_dir() or (d / "failed").is_dir()):
                    continue
                seen.add(d / "synth_nn")
                rel = d.relative_to(root)
                jobs = [json.loads(l) for l in res.read_text().splitlines() if l.strip()]
                start = len(rows)
                for j in jobs:
                    b = j.get("B")
                    md = next((p for p in (d / "synth_nn" / f"B{b}", d / "failed" / f"B{b}") if p.is_dir()), None)
                    row, orig = model_row(exp, root, rel, b, j.get("nn"), md, j)
                    keys |= set(row)
                    rows.append(row)
                    if md:
                        add_code(code_tar, exp, root, md, orig)
                n_exp += len(jobs)
                run_rows.append(dict(experiment=exp, run=str(rel), jobs=len(jobs),
                                     with_accuracy=sum(r["accuracy"] is not None for r in rows[start:])))
            for sn in sorted(root.rglob("synth_nn")):         # standard nn-gpt layout without results.jsonl
                if sn in seen or not sn.is_dir():
                    continue
                rel, start = sn.parent.relative_to(root), len(rows)
                for md in sorted(p for p in sn.iterdir() if p.is_dir() and p.name.startswith("B")):
                    orig = next(iter(sorted(md.glob("original_*.py"))), None)
                    nn = orig.stem.replace("original_", "", 1) if orig else ""
                    row, orig = model_row(exp, root, rel, md.name[1:], nn, md, {})
                    keys |= set(row)
                    rows.append(row)
                    add_code(code_tar, exp, root, md, orig)
                n_exp += len(rows) - start
                run_rows.append(dict(experiment=exp, run=str(rel), jobs=len(rows) - start,
                                     with_accuracy=sum(r["accuracy"] is not None for r in rows[start:])))
        with tarfile.open(out / "logs" / f"{exp}.tar.gz", "w:gz") as log_tar, \
                tarfile.open(out / "data" / "raw" / f"{exp}.tar.gz", "w:gz") as raw_tar:
            for f in sorted(root.rglob("*")):
                if not f.is_file() or f.stat().st_size > 50_000_000:
                    continue
                r = f.relative_to(root)
                if f.suffix == ".log" or "report" in f.name:
                    log_tar.add(f, arcname=f"{exp}/{r}")
                if ("synth_nn" not in r.parts and "failed" not in r.parts and "work" not in r.parts
                        and f.suffix in TEXT and f.stat().st_size <= SMALL):
                    raw_tar.add(f, arcname=f"{exp}/{r}")
        print(f"{exp:58s} jobs {n_exp:5d}")
    order = ["experiment", "run", "B", "nn", "has_code", "accuracy", "model_dir", "new_nn_md5", "original",
             "original_md5"]
    cols = order + sorted(k for k in keys if k not in order)
    with open(out / "data" / "models.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    with open(out / "data" / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["experiment", "run", "jobs", "with_accuracy"])
        w.writeheader()
        w.writerows(run_rows)
    print(f"models.csv: {len(rows)} rows, {sum(r['accuracy'] is not None for r in rows)} with accuracy; "
          f"runs.csv: {len(run_rows)} runs -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
