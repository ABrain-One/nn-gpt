"""E14 Gate 1 setup, AMENDED 17 Nov (CPU only, no training). Builds the 11 run folders for retrain_exp_e14.py.
Amendment: the arm <net>_R (record's lr/momentum under the candidates' own SGD) is replaced by <net>_A: the candidate with
the record's training functions (e14_transplant.py; AdamW as in the record) under the record's settings R.

Usage (on .57, venv active, from ~/nn-gpt):
  python ~/e13/e14_gate1_setup_v2.py ~/E13_qwen38_replace-and-verify_web-forced-vs-own_27nets ~/e13/gate1_A \
      ~/E14_gate1A_record-vs-top5-same-recipe_1epoch
Runs (5 model folders each, B0..B4 = 5 trainings):
  record          GenFractalNet-be935b7b (code and epoch-1 record from the installed NN Dataset) under R
  <net>_A         candidate with the record's train_setup/learn (code from GATE1_A_DIR/<net>.py) under R (via --prm_json)
  <net>_E         the same candidate with its E13 hyperparameters (dataframe.df unchanged)
R is read from the record's database entry. Each folder holds new_nn.py, dataframe.df and, under R, prm_override.json.
Candidate code is checked against the md5 of E13_export/candidates/<net>/<arm>.py; any mismatch stops the setup.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

import ab.nn.api as api

E13 = Path(sys.argv[1]).expanduser() / "verify57"
ADIR = Path(sys.argv[2]).expanduser()
OUT = Path(sys.argv[3]).expanduser()
A_MD5 = {"DPN131": "7928987cfa8cc6105157a7c171ba39a0", "DPN107": "be2289acf98fd41d2094281505b3f72e",
         "SwinTransformer": "5344fcc1a8a9862b4d1a0ba0057beb3f", "DPN68": "c27478e172c1f45b2214807b0e839df7",
         "UNet2D": "9a6bb87bc743b5e7da8c541992652e24"}
RECORD = "GenFractalNet-be935b7beafbbdbd6338c39b635ef3f3"
CANDS = [("DPN131", "verify_small", "190c41126562ff0752839ca07c052e96"),
         ("DPN107", "verify_r18", "96096d048f8cb6b4b3ecffd2fa609b3b"),
         ("SwinTransformer", "verify_own", "025c4103d3a1d20b33dccfad657bf9dd"),
         ("DPN68", "verify_own", "17af95e9c4a220f6c86aada0c4e3b9bc"),
         ("UNet2D", "verify_force", "1b3ea4995c9876c92a70eb95e089e0f2")]
N = 5
short = lambda n: n.split("-")[0] if n.count("-") >= 4 else n  # noqa: E731 (as in e13_export.py)

if OUT.exists():
    sys.exit(f"{OUT} exists: refusing to overwrite (delete it or choose another name)")


def prm_dict(p):
    return p if isinstance(p, dict) else json.loads(str(p).replace("'", '"'))


def make_run(name, src_code, src_df, override):
    run = OUT / name
    rows = []
    for b in range(N):
        d = run / "synth_nn" / f"B{b}"
        d.mkdir(parents=True)
        shutil.copy2(src_code, d / "new_nn.py")
        shutil.copy2(src_df, d / "dataframe.df")
        if override:
            (d / "prm_override.json").write_text(json.dumps(override))
        rows.append({"nn": name, "B": b, "code": True})
    (run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "run_meta.json").write_text(json.dumps({"jobs": N, "run": name, "prm_override": override}, indent=1))


# record model and R
df = api.data(only_best_accuracy=True, task="img-classification", dataset="cifar-10", metric="acc", nn=RECORD)
row = df[df.epoch == 1].sort_values("accuracy", ascending=False).iloc[0].copy()
prm = prm_dict(row["prm"])
R = {k: prm[k] for k in ("lr", "batch", "momentum", "transform")}
print(f"record {RECORD}: epoch 1, accuracy {row['accuracy'] * 100:.2f}, prm {prm}")
print(f"R = {R}")
assert R["batch"] == 64 and R["transform"] == "norm_32_flip", "record prm differs from the 17 Nov read"
row["prm"] = prm
tmp = OUT / "_src"
tmp.mkdir(parents=True)
(tmp / "record.py").write_text(row["nn_code"])
row.drop(labels=[c for c in ("nn_code",) if c in row.index]).to_pickle(tmp / "record.df")
make_run("record", tmp / "record.py", tmp / "record.df", R)

# candidates
for net, run_name, md5 in CANDS:
    src = None
    for line in (E13 / run_name / "results.jsonl").read_text().splitlines():
        r = json.loads(line) if line.strip() else None
        if r and short(r["nn"]) == net and (E13 / run_name / "synth_nn" / f"B{r['B']}" / "new_nn.py").is_file():
            src = E13 / run_name / "synth_nn" / f"B{r['B']}"
            break
    if src is None:
        sys.exit(f"{net}: no verified folder in {run_name}")
    got = hashlib.md5((src / "new_nn.py").read_bytes()).hexdigest()
    if got != md5:
        sys.exit(f"{net}: md5 {got} != {md5} (E13_export) -> stop")
    e_prm = prm_dict(pd.read_pickle(src / "dataframe.df").get("prm"))
    print(f"{net:16s} from {src}  md5 ok  E13 prm: lr {e_prm.get('lr')} batch {e_prm.get('batch')} "
          f"momentum {e_prm.get('momentum')} transform {e_prm.get('transform')}")
    a_code = ADIR / f"{net}.py"
    got_a = hashlib.md5(a_code.read_bytes()).hexdigest()
    if got_a != A_MD5[net]:
        sys.exit(f"{net}: transplanted code md5 {got_a} != {A_MD5[net]} -> stop")
    make_run(f"{net}_A", a_code, src / "dataframe.df", R)
    make_run(f"{net}_E", src / "new_nn.py", src / "dataframe.df", None)

order = ["record"] + [f"{n}_{s}" for n, _, _ in CANDS for s in ("A", "E")]
(OUT / "run_order.txt").write_text("\n".join(order) + "\n")
print(f"\n{len(order)} runs x {N} = {len(order) * N} trainings in {OUT}; order: {' '.join(order)}")
