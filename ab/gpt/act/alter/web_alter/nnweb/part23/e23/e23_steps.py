"""E22 bookkeeping steps (no LLM, no training). Accuracies: eval_info.json of trainings that used their settings.

  screen   OUT BAR WEB_GEN NOWEB_GEN     runs record (2 copies of BAR), web, noweb (every proposal with new_nn.py)
  history  ARM OUT.json SCREEN [...]      this arm's screened designs (idea = first sentence of its <reason>, accuracy,
                                          code, ArchUID) and the record's mean screen accuracy, for the next round
  rescreen ROOT OUT BAR                   top 3 per arm over all rounds by screen accuracy (ties: earlier round, lower
                                          B), 2 more trainings each; record 2 copies
  select   ROOT OUT BAR                   per arm the 2 with the highest mean over screen + rescreen (at least 2 runs;
                                          ties: higher screen accuracy) -> verify runs record, web_cand_1, noweb_cand_1,
                                          web_cand_2, noweb_cand_2, 10 copies each; ROOT/selection.json
Builders refuse an existing OUT and write results.jsonl, run_meta.json and run_order.txt for retrain_exp_e14.py.
"""
import ast
import json
import re
import shutil
import statistics as st
import sys
from pathlib import Path

KEEP = ("new_nn.py", "dataframe.df", "prm_override.json", "prm_source.txt", "evidence.json")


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


def acc(d):
    f = d / "eval_info.json"
    if not f.is_file():
        return None
    p = json.loads(f.read_text())["eval_args"]["prm"]
    p = p if isinstance(p, dict) else ast.literal_eval(p)
    over = json.loads((d / "prm_override.json").read_text())
    return p["accuracy"] * 100 if all(p.get(k) == v for k, v in over.items()) else None


def source(d):
    for line in (d.parents[1] / "results.jsonl").read_text().splitlines():
        x = json.loads(line)
        if x["B"] == int(d.name[1:]):
            return Path(x["source"])
    raise KeyError(d)


def screened(screen, arm):
    for d in sorted((screen / arm / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
        yield d, acc(d)


def idea(gen_dir):
    f = gen_dir / "full_output.txt"
    r = re.findall(r"<reason>(.*?)</reason>", f.read_text(errors="replace"), re.S) if f.is_file() else []
    s = re.sub(r"\s+", " ", r[-1]).strip() if r else "(no reason given)"
    return re.split(r"(?<=[.!?])\s", s)[0][:220]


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
    hist, recs = [], []
    for s in sys.argv[4:]:
        s = Path(s).expanduser()
        recs += [a for _, a in screened(s, "record") if a is not None]
        for d, a in screened(s, arm):
            g = source(d)
            att = json.loads((g / "attempts.json").read_text())
            hist.append({"idea": idea(g), "acc": a, "code": (d / "new_nn.py").read_text(),
                         "arch_uid": next((x.get("arch_uid") for x in reversed(att) if x.get("arch_uid")), None)})
    for h in hist:
        h["record_acc"] = st.mean(recs) if recs else None
    out.write_text(json.dumps(hist, indent=1))
    print(f"{arm}: {len(hist)} screened designs -> {out}")
elif cmd == "rescreen":
    root, out, bar = Path(sys.argv[2]).expanduser(), fresh(sys.argv[3]), Path(sys.argv[4]).expanduser()
    pool = {}
    for arm in ("web", "noweb"):
        c = []
        for rd in sorted(root.glob("r*/screen"), key=lambda p: int(p.parent.name[1:])):
            for d, a in screened(rd, arm):
                if a is not None:
                    c.append((-a, int(rd.parent.name[1:]), int(d.name[1:]), str(source(d))))
        c.sort()
        pool[arm] = [{"name": f"{arm}_c{i + 1}", "screen": -x[0], "round": x[1], "B": x[2], "source": x[3]}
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
elif cmd == "select":
    root, out, bar = Path(sys.argv[2]).expanduser(), fresh(sys.argv[3]), Path(sys.argv[4]).expanduser()
    pool = json.loads((root / "rescreen_pool.json").read_text())
    R = root / "rescreen"
    sel = {}
    for arm, cands in pool.items():
        rank = []
        for p in cands:
            v = [p["screen"]] + [a for _, a in screened(R, p["name"]) if a is not None]
            p["runs"] = [round(x, 2) for x in v]
            if len(v) >= 2:
                rank.append((-st.mean(v), -p["screen"], p))
        rank.sort(key=lambda r: r[:2])
        for i in (0, 1):
            sel[f"{arm}_cand_{i + 1}"] = rank[i][2] if i < len(rank) else None
    make_run(out, "record", [bar] * 10)
    order = ["record"]
    for name in ("web_cand_1", "noweb_cand_1", "web_cand_2", "noweb_cand_2"):
        if sel.get(name):
            make_run(out, name, [sel[name]["source"]] * 10)
            order.append(name)
    (out / "run_order.txt").write_text("\n".join(order) + "\n")
    (root / "selection.json").write_text(json.dumps({"selected": sel, "pool": pool}, indent=1))
    print(f"{out}: " + ", ".join(order) + " x 10")
else:
    sys.exit(f"unknown step {cmd}")
