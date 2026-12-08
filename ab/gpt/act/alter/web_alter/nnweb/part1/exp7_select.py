"""Exp 7, between the phases: pick one candidate per network from the discovery training, by the rule fixed on 31 Oct.

Rule: for each network, the candidate is the Qwen model with the highest discovery accuracy (ties: lowest B), if that
accuracy is above the mean of the same network's discovery originals; otherwise the network has no candidate (the
system keeps the original). Then builds two run folders for retrain_exp.py:
  verify_candidates: each candidate's new_nn.py 5 times (samples 0..4), with its dataframe.df and original_*.py
  verify_originals:  the same network's original 5 times
Writes candidates.json (every network: chosen B, accuracy, originals mean, reason). Reads only; refuses to overwrite.
Usage (venv active): python ~/thesis_evidence/exp7_select.py ~/exp7_d ~/exp7_runs
"""
import json
import shutil
import statistics as st
import sys
from pathlib import Path

REPEATS = 5


def read(run):
    out = []
    for line in (run / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        d = run / "synth_nn" / f"B{r['B']}"
        acc = None
        if r.get("code") and (d / "eval_info.json").exists():
            acc = json.loads((d / "eval_info.json").read_text())["eval_results"]["accuracy"] * 100
        out.append(dict(nn=r["nn"], B=int(r["B"]), acc=acc, dir=d))
    return out


train, runs = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
outs = [runs / "verify_candidates", runs / "verify_originals", runs / "candidates.json"]
if any(p.exists() for p in outs):
    sys.exit(f"[exp7_select] output exists: {[str(p) for p in outs if p.exists()]}")
Q, O = read(train / "qwen"), read(train / "originals")
nets = sorted({r["nn"] for r in O} | {r["nn"] for r in Q})
cand, rows_c, rows_o, b = {}, [], [], 0
for nn in nets:
    o = [r["acc"] for r in O if r["nn"] == nn and r["acc"] is not None]
    q = sorted((r for r in Q if r["nn"] == nn and r["acc"] is not None), key=lambda r: (-r["acc"], r["B"]))
    om = st.mean(o) if o else None
    if not q or om is None or q[0]["acc"] <= om:
        why = "no trained Qwen model" if not q else "no trained original" if om is None else "best Qwen model not above originals mean"
        cand[nn] = dict(candidate=None, originals_mean=om, best_qwen=q[0]["acc"] if q else None, reason=why)
        continue
    c = q[0]
    cand[nn] = dict(candidate=f"B{c['B']}", accuracy=c["acc"], originals_mean=om, n_originals=len(o),
                    reason="best Qwen model above originals mean")
    orig = sorted(c["dir"].glob("original_*.py"))
    for k in range(REPEATS):
        for kind, src, rows in (("verify_candidates", c["dir"] / "new_nn.py", rows_c),
                                ("verify_originals", orig[0], rows_o)):
            d = runs / kind / "synth_nn" / f"B{b}"
            d.mkdir(parents=True)
            shutil.copy2(src, d / "new_nn.py")
            shutil.copy2(orig[0], d / orig[0].name)
            shutil.copy2(c["dir"] / "dataframe.df", d / "dataframe.df")
            rows.append(dict(B=b, nn=nn, sample=k, code=True, source=f"discovery B{c['B']}"))
        b += 1
for kind, rows in (("verify_candidates", rows_c), ("verify_originals", rows_o)):
    (runs / kind).mkdir(parents=True, exist_ok=True)
    (runs / kind / "synth_nn").mkdir(exist_ok=True)
    (runs / kind / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (runs / kind / "run_meta.json").write_text(json.dumps(dict(experiment="exp7-verify", kind=kind, repeats=REPEATS,
                                                              selected_from=str(train)), indent=1))
(runs / "candidates.json").write_text(json.dumps(cand, indent=1))
n = sum(v["candidate"] is not None for v in cand.values())
print(f"[exp7_select] {len(nets)} networks, {n} with a candidate, {len(rows_c)} candidate and {len(rows_o)} original jobs")
for nn, v in cand.items():
    print(f"  {nn[:22]:22s} {v['candidate'] or '-':5s} " + (f"{v['accuracy']:6.2f} vs originals mean {v['originals_mean']:6.2f}"
                                                         if v["candidate"] else v["reason"]))
