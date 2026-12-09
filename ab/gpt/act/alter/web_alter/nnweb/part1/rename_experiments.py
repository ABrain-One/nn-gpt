"""Rename finished experiment folders on .57 to their descriptive names (3 Nov). Nothing inside a run changes.
Per experiment: a parent folder ~/E<n>_<name>/; the run folders move into it under plain names (generation,
training, phase1_training, ...); reports, logs and manifests move along. Each manifest is rewritten with the new paths
(manifest_*.md5 inside the parent, paths relative to the parent) and checked with md5sum -c, which proves that no
file changed. The old manifest is kept next to it as *.md5.old. A read-only run folder is made writable only at its
top level for the move (Linux needs that to move a directory) and set back to its old mode at once.
Running experiments (E10 = Exp 8, the web search) and all code (~/nn-gpt*, ~/thesis_evidence) are not touched.
Default is a dry run; --apply moves. Appends every move to ~/RENAMES.txt."""
import os
import subprocess
import sys
from pathlib import Path

H = Path.home()
EXPS = [
    ("E4-E6_llama70b_verified-note-and-forced-change_13nets",
     {"oracle": "runs"},
     {"oracle_report.txt": "E4_report.txt", "forced_report.txt": "E5_report.txt",
      "originals_report.txt": "E6_report.txt", "oracle.log": "E4_oracle.log", "forced.log": "E5_forced.log",
      "orig.log": "E6_originals.log"},
     {"manifest_oracle_29oct.md5": "manifest_29oct.md5"}),
    ("E7_qwen36_editfewshot_note-vs-nonote-vs-original_13nets",
     {"exp5_runs": "generation", "exp5": "training"},
     {"exp5_report.txt": "report.txt", "exp5_train.log": "training.log", "vllm_qwen.log": "vllm.log"},
     {"manifest_exp5_gen.md5": "manifest_generation.md5", "manifest_exp5_train.md5": "manifest_training.md5"}),
    ("E8_llama70b_forced-layout-vs-original_3dpn",
     {"exp6_runs": "generation", "exp6": "training"},
     {"exp6_report.txt": "report.txt", "exp6_train.log": "training.log"},
     {"manifest_exp6_gen.md5": "manifest_generation.md5", "manifest_exp6_train.md5": "manifest_training.md5"}),
    ("E9_qwen36_find-and-verify_noweb_27nets",
     {"exp7_runs": "generation", "exp7_d": "phase1_training", "exp7_v": "phase2_training"},
     {"exp7_report.txt": "report.txt", "exp7_run.log": "run.log", "exp7_train_d.log": "phase1_training.log",
      "exp7_train_v.log": "phase2_training.log", "vllm_qwen_exp7.log": "vllm.log"},
     {"manifest_exp7_gen.md5": "manifest_generation.md5", "manifest_exp7_train_d.md5": "manifest_phase1_training.md5",
      "manifest_exp7_train_v.md5": "manifest_phase2_training.md5"}),
]


# manifests written from inside their run folder (paths relative to that folder)
BASE = {"manifest_exp5_gen.md5": "exp5_runs", "manifest_exp6_gen.md5": "exp6_runs"}


def new_path(p, dirs, base=None):
    """Manifest path (relative to ~, to base, or absolute) -> path relative to the experiment parent, or None."""
    rel = p[len(str(H)) + 1:] if p.startswith(str(H) + "/") else (f"{base}/{p}" if base else p)
    for old, new in dirs.items():
        if rel == old or rel.startswith(old + "/"):
            return new + rel[len(old):]
    return None


def plan():
    problems, moves = [], []
    for name, dirs, files, mans in EXPS:
        parent = H / name
        if parent.exists():
            problems.append(f"{parent} exists")
        for old in list(dirs) + list(files) + list(mans):
            if not (H / old).exists():
                problems.append(f"missing ~/{old}")
        for old in mans:
            if (H / old).exists():
                lines = (H / old).read_text().splitlines()
                bad = [l for l in lines if new_path(l.split("  ", 1)[1], dirs, BASE.get(old)) is None]
                if bad:
                    problems.append(f"~/{old}: {len(bad)} of {len(lines)} lines outside the moved folders, e.g. {bad[0][:90]}")
        moves.append((name, dirs, files, mans))
    return problems, moves


def main(apply):
    problems, moves = plan()
    for name, dirs, files, mans in moves:
        print(f"~/{name}/")
        for o, n in {**dirs, **files, **mans}.items():
            print(f"    ~/{o:28s} -> {n}")
    if problems:
        print("\nNOT READY:\n  " + "\n  ".join(problems))
        sys.exit(1)
    if not apply:
        print("\ndry run OK (nothing moved); run again with --apply")
        return
    log = open(H / "RENAMES.txt", "a")
    for name, dirs, files, mans in moves:
        parent = H / name
        parent.mkdir()
        for old, new in dirs.items():
            src, mode = H / old, (H / old).stat().st_mode & 0o7777
            os.chmod(src, mode | 0o200)
            src.rename(parent / new)
            os.chmod(parent / new, mode)
            log.write(f"~/{old} -> ~/{name}/{new}\n")
        for old, new in files.items():
            (H / old).rename(parent / new)
            log.write(f"~/{old} -> ~/{name}/{new}\n")
        for old, new in mans.items():
            out = []
            for l in (H / old).read_text().splitlines():
                h, p = l.split("  ", 1)
                out.append(f"{h}  {new_path(p, dirs, BASE.get(old))}")
            (parent / new).write_text("\n".join(out) + "\n")
            (H / old).rename(parent / (new + ".old"))
            r = subprocess.run(["md5sum", "-c", "--quiet", new], cwd=parent, capture_output=True, text=True)
            status = "OK" if r.returncode == 0 else "FAILED\n" + (r.stdout + r.stderr)[:2000]
            print(f"{name}/{new}: {len(out)} files, md5sum -c {status}")
            log.write(f"~/{old} -> ~/{name}/{new} (paths rewritten, md5sum -c {status.splitlines()[0]})\n")
            if r.returncode:
                sys.exit(1)
    log.close()
    print("done; mapping appended to ~/RENAMES.txt")


if __name__ == "__main__":
    main("--apply" in sys.argv)
