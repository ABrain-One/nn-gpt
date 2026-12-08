"""Export E13 as plain files for the paper project (read-only on the E13 folder).

Usage: python3 e13_export.py ~/E13_qwen38_replace-and-verify_web-forced-vs-own_27nets ~/E13_export
Writes into OUT:
  generated_models.csv        one row per generated model (675): arm, B, network, sample, LLM job fields, and from
                              generation/<arm>/structure.csv the structural class, kept share and parameters
  generated_code.jsonl        one line per generated model with code: arm, B, network, the full new_nn.py
  screen_trainings.csv        one row per screen folder (732): arm, B, network, accuracy (%) or the reason for none
  verify_trainings.csv        one row per verify training (420): arm, B, network, sample, source, accuracy (%)
  candidates/<network>/<arm>.py   code of every verified candidate and of the original
  report.txt, structure_generation.txt, selection/candidates.json, inputs/..., logs/*.log, manifests/*.md5
Standard library only.
"""
import csv
import json
import shutil
import sys
from pathlib import Path

E = Path(sys.argv[1]).expanduser()
OUT = Path(sys.argv[2]).expanduser()
OUT.mkdir(parents=True, exist_ok=True)
GEN_ARMS = ["force1", "force2", "force3", "own", "small", "r18"]
short = lambda n: n.split("-")[0] if n.count("-") >= 4 else n  # noqa: E731


def rows(f):
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.is_file() else []


def acc_of(d):
    f = d / "eval_info.json"
    if f.is_file():
        return round(json.loads(f.read_text())["eval_results"]["accuracy"] * 100, 4), "result"
    if (d / "error.txt").is_file():
        return None, (d / "error.txt").read_text().strip().splitlines()[0][:120]
    return None, "no result"


# 1. generated models + code
gen_rows, n_code = [], 0
with open(OUT / "generated_code.jsonl", "w") as code_out:
    for arm in GEN_ARMS:
        run = E / "generation" / arm
        struct = {}
        sf = run / "structure.csv"
        if sf.is_file():
            with open(sf) as f:
                for r in csv.DictReader(f):
                    struct[str(r.get("B"))] = r
        for r in rows(run / "results.jsonl"):
            b = str(r["B"])
            row = {"arm": arm, "B": r["B"], "network": short(r["nn"])}
            for k, v in r.items():
                if k in ("B", "nn", "extra_info"):
                    continue
                row[k] = v if not isinstance(v, (list, dict)) else json.dumps(v)
            for k, v in struct.get(b, {}).items():
                if k not in ("B", "nn"):
                    row["structure_" + k] = v
            gen_rows.append(row)
            f = run / "synth_nn" / f"B{b}" / "new_nn.py"
            if f.is_file():
                code_out.write(json.dumps({"arm": arm, "B": r["B"], "network": short(r["nn"]),
                                           "code": f.read_text(errors="replace")}) + "\n")
                n_code += 1
cols = []
for r in gen_rows:
    cols += [k for k in r if k not in cols]
with open(OUT / "generated_models.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(gen_rows)


# 2. screen and verify trainings
def trainings(base, runs, path):
    out = []
    for arm, run in runs.items():
        for r in rows(base / run / "results.jsonl"):
            d = base / run / "synth_nn" / f"B{r['B']}"
            acc, status = acc_of(d) if d.is_dir() else (None, "no code")
            out.append({"arm": arm, "B": r["B"], "network": short(r["nn"]), "sample": r.get("sample"),
                        "source": r.get("source", ""), "accuracy_pct": acc, "status": status})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    return out


scr = trainings(E / "screen57", {a: a for a in GEN_ARMS + ["originals"]}, OUT / "screen_trainings.csv")
ver = trainings(E / "verify57", {"force": "verify_force", "own": "verify_own", "small": "verify_small",
                                 "r18": "verify_r18", "original": "originals"}, OUT / "verify_trainings.csv")

# 3. candidate code (first verify copy of each candidate and of each original)
n_cand = 0
for arm, run in {"force": "verify_force", "own": "verify_own", "small": "verify_small", "r18": "verify_r18",
                 "original": "originals"}.items():
    seen = set()
    for r in rows(E / "verify57" / run / "results.jsonl"):
        net = short(r["nn"])
        f = E / "verify57" / run / "synth_nn" / f"B{r['B']}" / "new_nn.py"
        if net in seen or not f.is_file():
            continue
        seen.add(net)
        (OUT / "candidates" / net).mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, OUT / "candidates" / net / f"{arm}.py")
        n_cand += 1

# 4. report, inputs, logs, manifests
for f in ["report.txt", "structure_generation.txt"]:
    if (E / f).is_file():
        shutil.copy2(E / f, OUT / f)
for sub in ["selection/candidates.json"]:
    (OUT / Path(sub).parent).mkdir(parents=True, exist_ok=True)
    shutil.copy2(E / sub, OUT / sub)
if (E / "inputs").is_dir():
    shutil.copytree(E / "inputs", OUT / "inputs", dirs_exist_ok=True)
(OUT / "logs").mkdir(exist_ok=True)
(OUT / "manifests").mkdir(exist_ok=True)
for f in E.glob("*.log"):
    shutil.copy2(f, OUT / "logs" / f.name)
main = Path("~/E13_main_run.log").expanduser()
if main.is_file():
    shutil.copy2(main, OUT / "logs" / main.name)
for f in E.glob("manifest_*.md5"):
    shutil.copy2(f, OUT / "manifests" / f.name)

print(f"generated models {len(gen_rows)} (with code {n_code}); screen rows {len(scr)}; verify rows {len(ver)}; "
      f"candidate files {n_cand}")
print(f"files: {sum(1 for p in OUT.rglob('*') if p.is_file())}; "
      f"size {sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) / 1e6:.1f} MB")
