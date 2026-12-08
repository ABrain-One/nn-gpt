"""E12, between find and verify (rule pre-registered 5 Nov, as in E9/E10): per network and arm (web, own), the
candidate is the single model with the highest find accuracy among all models of that arm's changes (runs web1-3 or
own1-3; ties: lower run, lower B), if that accuracy is above the mean of the network's find originals; otherwise the
arm has no candidate for that network (G = 0). Builds verify_web, verify_own (the candidate's new_nn.py 5 times) and
verify_originals (the network's original 5 times, one set per network with any candidate), and candidates.json.
Find folders may be several (one per machine, each with its own networks). Reads only; refuses to overwrite.
Usage: python e12_select.py OUT_DIR FIND_DIR [FIND_DIR ...]"""
import json
import shutil
import statistics as st
import sys
from pathlib import Path

REPEATS = 5
out, finds = Path(sys.argv[1]).expanduser(), [Path(x).expanduser() for x in sys.argv[2:]]
if out.exists():
    sys.exit(f"[e12_select] {out} exists")


def read(run):
    res = []
    if not (run / "results.jsonl").exists():
        return res
    for line in (run / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        d = run / "synth_nn" / f"B{r['B']}"
        acc = None
        if r.get("code") and (d / "eval_info.json").exists():
            acc = json.loads((d / "eval_info.json").read_text())["eval_results"]["accuracy"] * 100
        res.append(dict(nn=r["nn"], B=int(r["B"]), acc=acc, dir=d, run=run.name))
    return res


M = {arm: [x for f in finds for k in (1, 2, 3) for x in read(f / f"{arm}{k}")] for arm in ("web", "own")}
O = [x for f in finds for x in read(f / "originals")]
nets = sorted({x["nn"] for x in O})
cand, rows, b = {}, {"verify_web": [], "verify_own": [], "verify_originals": []}, 0
out.mkdir(parents=True)
for nn in nets:
    o = [x["acc"] for x in O if x["nn"] == nn and x["acc"] is not None]
    om = st.mean(o) if o else None
    cand[nn] = dict(originals_mean=om, n_originals=len(o))
    chosen = {}
    for arm in ("web", "own"):
        q = sorted((x for x in M[arm] if x["nn"] == nn and x["acc"] is not None), key=lambda x: (-x["acc"], x["run"], x["B"]))
        tried = sorted({x["run"] for x in M[arm] if x["nn"] == nn})
        if not q or om is None or q[0]["acc"] <= om:
            why = ("no change" if not tried else "no trained model" if not q else "no trained original" if om is None
                   else "best model not above originals mean")
            cand[nn][arm] = dict(candidate=None, changes=tried, best=q[0]["acc"] if q else None, reason=why)
            continue
        c = q[0]
        chosen[arm] = c
        cand[nn][arm] = dict(candidate=f"{c['run']} B{c['B']}", accuracy=c["acc"], changes=tried,
                             trained=len(q), reason="best model above originals mean")
    if not chosen:
        continue
    any_c = next(iter(chosen.values()))
    orig = sorted(any_c["dir"].glob("original_*.py"))[0]
    for k in range(REPEATS):
        for kind, src in [(f"verify_{arm}", c["dir"] / "new_nn.py") for arm, c in chosen.items()] + [("verify_originals", orig)]:
            d = out / kind / "synth_nn" / f"B{b}"
            d.mkdir(parents=True)
            shutil.copy2(src, d / "new_nn.py")
            shutil.copy2(orig, d / orig.name)
            shutil.copy2(any_c["dir"] / "dataframe.df", d / "dataframe.df")
            rows[kind].append(dict(B=b, nn=nn, sample=k, code=True, source=str(src.parent.relative_to(src.parents[2]))))
        b += 1
for kind, rr in rows.items():
    (out / kind / "synth_nn").mkdir(parents=True, exist_ok=True)
    (out / kind / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rr))
    (out / kind / "run_meta.json").write_text(json.dumps(dict(experiment="e12-verify", kind=kind, repeats=REPEATS,
                                                             selected_from=[str(f) for f in finds]), indent=1))
(out / "candidates.json").write_text(json.dumps(cand, indent=1))
for arm in ("web", "own"):
    print(f"[e12_select] {arm}: candidates for {sum(cand[n].get(arm, {}).get('candidate') is not None for n in nets)} "
          f"of {len(nets)} networks with originals")
print(f"[e12_select] jobs: " + ", ".join(f"{k} {len(v)}" for k, v in rows.items()))
