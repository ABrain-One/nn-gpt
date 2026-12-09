"""E21 bookkeeping steps (no LLM, no training). Subcommands:

  screen  OUT BAR WEB_GEN NOWEB_GEN   runs record (2 copies of BAR), web, noweb (every proposal with new_nn.py)
  history ARM OUT.json PRED.csv [...]  this arm's configurations with their screening results, for the next round
  rescreen ROOT OUT BAR               top 3 per arm over both rounds by predicted best (ties: epoch-2 accuracy, then
                                      earlier round, lower B), 2 more 2-epoch trainings each; record 2 copies
  final   ROOT                        per arm the rescreen candidate with the highest mean predicted best over its 3
                                      trainings (screen + rescreen; ties: mean epoch-2), -> ROOT/finals.json
  verify  ROOT OUT BAR N              runs record, web_final, noweb_final, N copies each (for --epochs 50)
PRED.csv files come from e21_predict.py (columns run, B, folder, e1, e2, pred, pred_epoch, error).
Every builder refuses an existing OUT and writes results.jsonl, run_meta.json and run_order.txt for retrain_exp_e14.py.
"""
import csv
import json
import shutil
import statistics as st
import sys
from pathlib import Path

KEEP = ("new_nn.py", "dataframe.df", "prm_override.json", "prm_source.txt", "cfg.json")


def make_run(out, name, srcs):
    rows = []
    for k, src in enumerate(srcs):
        d = out / name / "synth_nn" / f"B{k}"
        d.mkdir(parents=True)
        for f in KEEP:
            if (Path(src) / f).is_file():
                shutil.copy2(Path(src) / f, d / f)
        rows.append({"nn": name, "B": k, "code": True, "source": str(src)})
    (out / name / "synth_nn").mkdir(parents=True, exist_ok=True)
    (out / name / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / name / "run_meta.json").write_text(json.dumps({"jobs": len(rows), "run": name}, indent=1))


def fresh(p):
    p = Path(p).expanduser()
    if p.exists():
        sys.exit(f"{p} exists")
    p.mkdir(parents=True)
    return p


def preds(*files):
    rows = []
    for f in files:
        for r in csv.DictReader(open(Path(f).expanduser())):
            for k in ("e1", "e2", "pred"):
                r[k] = float(r[k]) if r.get(k) not in (None, "") else None
            rows.append(r)
    return rows


def src_of(r):
    """Source proposal folder of a screened training (the gen folder its files were copied from)."""
    d = Path(r["folder"])
    for line in (d.parents[1] / "results.jsonl").read_text().splitlines():
        x = json.loads(line)
        if x["B"] == int(d.name[1:]):
            return x["source"]
    raise KeyError(d)


cmd = sys.argv[1]
if cmd == "screen":
    out, bar, web, noweb = fresh(sys.argv[2]), *(Path(a).expanduser() for a in sys.argv[3:6])
    make_run(out, "record", [bar, bar])
    n = {}
    for name, g in (("web", web), ("noweb", noweb)):
        srcs = [d for d in sorted((g / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])) if (d / "new_nn.py").is_file()]
        make_run(out, name, srcs)
        n[name] = len(srcs)
    (out / "run_order.txt").write_text("record\nweb\nnoweb\n")
    print(f"{out}: record 2, web {n['web']}, noweb {n['noweb']}")
elif cmd == "history":
    arm, out = sys.argv[2], Path(sys.argv[3]).expanduser()
    hist = []
    for r in preds(*sys.argv[4:]):
        if r["run"] != arm:
            continue
        cfg = json.loads((Path(src_of(r)) / "cfg.json").read_text())
        h = {"cfg": {k: cfg[k] for k in ("backbone_a", "backbone_b", "optimizer", "lr", "weight_decay")}}
        h.update({"e1": r["e1"], "e2": r["e2"], "pred": r["pred"]} if r["pred"] is not None else {"error": r.get("error")})
        hist.append(h)
    out.write_text(json.dumps(hist, indent=1))
    print(f"{arm}: {len(hist)} configurations with results -> {out}")
elif cmd == "rescreen":
    root, out, bar = Path(sys.argv[2]).expanduser(), fresh(sys.argv[3]), Path(sys.argv[4]).expanduser()
    pool = {}
    for arm in ("web", "noweb"):
        c = []
        for rnd in (1, 2):
            for r in preds(root / f"r{rnd}" / "pred.csv"):
                if r["run"] == arm and r["pred"] is not None:
                    c.append((-r["pred"], -(r["e2"] or 0), rnd, int(r["B"]), src_of(r)))
        c.sort()
        pool[arm] = [{"name": f"{arm}_c{i + 1}", "pred": -x[0], "e2": -x[1], "round": x[2], "B": x[3], "source": x[4]}
                     for i, x in enumerate(c[:3])]
    make_run(out, "record", [bar, bar])
    order = ["record"]
    for i in range(3):
        for arm in ("web", "noweb"):
            if i < len(pool[arm]):
                p = pool[arm][i]
                make_run(out, p["name"], [p["source"], p["source"]])
                order.append(p["name"])
    (out / "run_order.txt").write_text("\n".join(order) + "\n")
    (root / "rescreen_pool.json").write_text(json.dumps(pool, indent=1))
    print(f"{out}: " + ", ".join(order))
elif cmd == "final":
    root = Path(sys.argv[2]).expanduser()
    pool = json.loads((root / "rescreen_pool.json").read_text())
    resc = preds(root / "rescreen" / "pred.csv")
    fin = {}
    for arm, cands in pool.items():
        best = None
        for p in cands:
            v = [p["pred"]] + [r["pred"] for r in resc if r["run"] == p["name"] and r["pred"] is not None]
            e = [p["e2"]] + [r["e2"] for r in resc if r["run"] == p["name"] and r["e2"] is not None]
            k = (st.mean(v), st.mean(e))
            p.update(mean_pred=round(k[0], 3), mean_e2=round(k[1], 3), n=len(v))
            if len(v) >= 2 and (best is None or k > (best["mean_pred"], best["mean_e2"])):
                best = p
        fin[arm] = best
    (root / "finals.json").write_text(json.dumps({"finals": fin, "pool": pool}, indent=1))
    print("finals: " + ", ".join(f"{a} {'chosen' if f else 'none'}" for a, f in fin.items()))
elif cmd == "verify":
    root, out, bar, n = Path(sys.argv[2]).expanduser(), fresh(sys.argv[3]), Path(sys.argv[4]).expanduser(), int(sys.argv[5])
    fin = json.loads((root / "finals.json").read_text())["finals"]
    make_run(out, "record", [bar] * n)
    order = ["record"]
    for arm in ("web", "noweb"):
        if fin.get(arm):
            make_run(out, f"{arm}_final", [fin[arm]["source"]] * n)
            order.append(f"{arm}_final")
    (out / "run_order.txt").write_text("\n".join(order) + "\n")
    print(f"{out}: {', '.join(order)} x {n}")
else:
    sys.exit(f"unknown step {cmd}")
