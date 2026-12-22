#!/usr/bin/env python3
"""Paper data for pipeline-v2 runs: per-candidate and per-generation tables, run configs and
logs, joined with the official metrics (plot_kto_cycles, compare_novelty_across_runs, run
first into <metrics_root>/<group>/) and checked against them.

  paper_data/runs.csv                        one row per run (settings from v2_config.json)
  paper_data/generations.csv                 one row per run and generation (metrics.json)
  paper_data/candidates/<run_id>.csv         one row per generated candidate
  paper_data/logs/{pipeline,configs,trainer_state}/<run_id>.*
  paper_data/logs/slurm/<file>.gz, logs/training/<run_id>.txt   (--slurm_glob)
  paper_data/MANIFEST.json                   per-run checks, file sizes, sha256

  python -m ab.gpt.act.kto.export_paper_data --out metrics_v2_final/paper_data \
      --metrics_root metrics_v2_final --group cifar10_genA_s43 /archive v2 43
"""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ab.gpt.act.kto.plot_kto_cycles import (
    _acc_from_eval_info, failed_generation_ids, renumber_map,
)

DESC = ("nodes", "edges", "depth", "params", "conv", "linear", "norm", "pool", "act", "add",
        "cat", "other")
CAND_COLS = (["gen", "orig_gen", "model_id", "gen_ok", "attempts", "gen_error", "hint",
              "reason", "role", "acc", "acc_eval", "stale_file", "jaccard", "lex_dup", "trace",
              "wl_hash", "struct_seen", "struct_seen_lemur", "dup", "rarity"]
             + [f"desc_{k}" for k in DESC]
             + ["official", "base_novel", "graph_novel", "wl_hash_official", "nearest_jaccard"])
GENERATORS = {"ABrain/NNGPT-UniqueArch-Rag": "A", "Qwen/Qwen2.5-Coder-7B-Instruct": "B"}
TRAIN_RE = re.compile(r"# GENERATION (\d+) / \d+|\{'(?:loss|train_runtime)': [^{}]*\}")


def _jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _b(v: Any) -> Any:
    return "" if v is None else int(bool(v))


def _v(v: Any) -> Any:
    return "" if v is None else v


def _rel(v: Any) -> Any:
    """Container paths in records -> the part after the run folder (no cluster paths)."""
    if isinstance(v, str) and v.startswith("/"):
        return v.split("/pref_v2/", 1)[1] if "/pref_v2/" in v else Path(v).name
    return v


def _flatten(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        elif isinstance(v, list):
            out[key] = "-".join(str(x) for x in v)
        else:
            out[key] = _rel(v)
    return out


def discover(root: Path, prefix: str, seed: int) -> List[Tuple[str, Path]]:
    pat = re.compile(rf"^out_{re.escape(prefix)}_(.+)_s{seed}$")
    runs = []
    for d in sorted(root.glob(f"out_{prefix}_*_s{seed}")):
        m = pat.match(d.name)
        if m and (d / "nngpt" / "pref_v2" / "v2_config.json").exists():
            runs.append((m.group(1), d / "nngpt" / "pref_v2"))
    return runs


def _official(metrics_root: Optional[Path], group: str):
    """(per-candidate novelty rows, per-cycle novelty totals, per-cycle plotter rows)."""
    cand: Dict[Tuple[str, int, str], Dict[str, str]] = {}
    per_cycle: Dict[Tuple[str, int], Dict[str, str]] = {}
    plot: Dict[Tuple[str, int], Dict[str, str]] = {}
    if metrics_root is None:
        return cand, per_cycle, plot
    nc = metrics_root / group / "novelty_compare"
    if (nc / "novelty_per_candidate.csv").exists():
        for r in csv.DictReader(open(nc / "novelty_per_candidate.csv", encoding="utf-8")):
            cand[(r["run"], int(r["orig_cycle"]), r["model_id"])] = r
    if (nc / "novelty_comparison.csv").exists():
        for r in csv.DictReader(open(nc / "novelty_comparison.csv", encoding="utf-8")):
            per_cycle[(r["run"], int(r["cycle"]))] = r
    for f in (metrics_root / group).glob("*/kto_cycle_summary.csv"):
        for r in csv.DictReader(open(f, encoding="utf-8")):
            plot[(f.parent.name, int(r["cycle"]))] = r
    return cand, per_cycle, plot


def export_run(run_dir: Path, exp: str, max_cycle: int, official, out_csv: Path) -> Dict[str, Any]:
    cand_off, cyc_off, plot_off = official
    st: Dict[str, Any] = {"candidates": 0, "official": 0, "base_novel": 0, "graph_novel": 0,
                          "evaluated": 0, "stale_files": 0, "stale_evaluated": 0,
                          "acc_mismatch": 0, "check_failures": []}
    rmap = renumber_map(run_dir, max_cycle)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(CAND_COLS)
        for orig, gen in sorted(rmap.items(), key=lambda kv: kv[1]):
            cdir = run_dir / f"cycle_{orig}"
            cands = {r.get("model_id"): r for r in _jsonl(cdir / "candidates.jsonl")}
            recs = {r.get("model_id"): r for r in _jsonl(cdir / "generation_records.jsonl")}
            failed = failed_generation_ids(cdir)
            nneval = cdir / "nneval"
            dirs = {d.name for d in nneval.iterdir() if d.is_dir()} if nneval.is_dir() else set()
            g = {"official": 0, "base_novel": 0, "graph_novel": 0, "evaluated": 0}
            for mid in sorted(set(cands) | set(recs) | dirs):
                c, rec = cands.get(mid, {}), recs.get(mid, {})
                gd = nneval / mid
                has_code = (gd / "new_nn.py").exists() or (gd / "new_nn.notnovel.py").exists()
                acc_eval = None
                if (gd / "eval_info.json").exists():
                    try:
                        acc_eval = _acc_from_eval_info(
                            json.loads((gd / "eval_info.json").read_text(encoding="utf-8")))
                    except Exception:  # noqa: BLE001
                        acc_eval = None
                stale = mid in failed and has_code
                if mid in failed:
                    st["stale_files"] += has_code
                    st["stale_evaluated"] += acc_eval is not None
                    acc_eval = None
                if acc_eval is not None:
                    g["evaluated"] += 1
                    if c.get("acc") is not None and abs(float(c["acc"]) - acc_eval) > 5e-5:
                        st["acc_mismatch"] += 1
                nv = cand_off.get((exp, orig, mid))
                if nv is not None:
                    g["official"] += 1
                    g["base_novel"] += int(nv["base_novel"])
                    g["graph_novel"] += int(nv["graph_novel"])
                desc = c.get("desc") or {}
                err = rec.get("error")
                w.writerow([
                    gen, orig, mid, _b(rec.get("ok", c.get("ok"))), _v(rec.get("attempts")),
                    err.split(":", 1)[0] if isinstance(err, str) else "",
                    _v(c.get("hint") or rec.get("diversity_hint")), _v(c.get("reason")),
                    _v(c.get("role")), _v(c.get("acc")), _v(acc_eval), int(stale),
                    _v(c.get("jaccard")), _b(c.get("lex_dup")), _v(c.get("trace")),
                    _v(c.get("wl_hash")), _b(c.get("struct_seen")),
                    _b(c.get("struct_seen_lemur")), _b(c.get("dup")), _v(c.get("rarity")),
                    *[_v(desc.get(k)) for k in DESC],
                    "" if not cand_off else int(nv is not None),
                    "" if nv is None else nv["base_novel"],
                    "" if nv is None else nv["graph_novel"],
                    "" if nv is None else nv["wl_hash"],
                    "" if nv is None else nv["nearest_jaccard"],
                ])
                st["candidates"] += 1
            for k in g:
                st[k] += g[k]
            ref = cyc_off.get((exp, gen))
            if ref is not None:
                for k, rk in (("official", "total"), ("base_novel", "base_novel"),
                              ("graph_novel", "graph_novel")):
                    if g[k] != int(ref[rk]):
                        st["check_failures"].append(f"gen {gen} {k} {g[k]} != novelty {ref[rk]}")
            elif cand_off:
                st["check_failures"].append(f"gen {gen} missing from novelty_comparison.csv")
            pref = plot_off.get((exp, gen))
            if pref is not None and pref.get("valid") not in (None, "") \
                    and g["evaluated"] != int(float(pref["valid"])):
                st["check_failures"].append(
                    f"gen {gen} evaluated {g['evaluated']} != plot valid {pref['valid']}")
    st["gens"] = len(rmap)
    return st


def generation_rows(run_dir: Path, run_id: str, max_cycle: int) -> List[Dict[str, Any]]:
    rows = []
    for orig, gen in sorted(renumber_map(run_dir, max_cycle).items(), key=lambda kv: kv[1]):
        f = run_dir / f"cycle_{orig}" / "metrics.json"
        m = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        m.pop("cycle", None)
        rows.append({"run_id": run_id, "gen": gen, "orig_gen": orig, **_flatten(m)})
    return rows


def run_row(run_dir: Path, run_id: str, group: str, exp: str, max_cycle: int) -> Dict[str, Any]:
    cfg = json.loads((run_dir / "v2_config.json").read_text(encoding="utf-8"))
    present = renumber_map(run_dir, 0)
    used = renumber_map(run_dir, max_cycle)
    trained, last_trained = 0, ""
    for orig in sorted(present):
        f = run_dir / f"cycle_{orig}" / "metrics.json"
        if f.exists() and json.loads(f.read_text(encoding="utf-8")).get("training", {}).get("success"):
            trained += orig in used
            last_trained = orig
    return {"run_id": run_id, "group": group, "experiment": exp,
            "generator": GENERATORS.get(cfg.get("base_model"), "?"),
            "gens_present": len(present), "gens_used": len(used), "gens_trained": trained,
            "last_trained_gen": last_trained, **_flatten(cfg)}


def _copy(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return True


def export_slurm_logs(files: List[Path], name_re: str, group: str, out: Path) -> Dict[str, int]:
    """Raw logs gzipped, plus each run's trainer log lines (per-step dicts) under generation
    markers, in job order."""
    pat = re.compile(name_re)
    per_run: Dict[str, List[str]] = {}
    matched = sorted((m.group(1), int(m.group(2)), f, m) for f in files
                     for m in [pat.match(f.name)] if m)
    for _, _, f, m in matched:
        dst = out / "logs" / "slurm" / (f.name + ".gz")
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "rb") as src, gzip.open(dst, "wb", compresslevel=9) as gz:
            shutil.copyfileobj(src, gz)
        lines = per_run.setdefault(f"{group}__{m.group(1)}", [])
        lines.append(f"@@ {f.name}")
        last = None
        for t in TRAIN_RE.finditer(f.read_text(encoding="utf-8", errors="replace")):
            if t.group(1):
                if t.group(1) != last:
                    lines.append(f"# GENERATION {t.group(1)}")
                    last = t.group(1)
            else:
                lines.append(t.group(0))
    for run_id, lines in per_run.items():
        p = out / "logs" / "training" / f"{run_id}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {k: sum(1 for x in v if x.startswith("{'loss'")) for k, v in per_run.items()}


def _write_csv(rows: List[Dict[str, Any]], path: Path, first: List[str]) -> None:
    cols = list(first) + sorted({k for r in rows for k in r} - set(first))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--metrics_root", default=None)
    ap.add_argument("--max_cycle", type=int, default=21)
    ap.add_argument("--group", nargs=4, action="append", default=[],
                    metavar=("LABEL", "ROOT", "PREFIX", "SEED"))
    ap.add_argument("--calibration", nargs=3, action="append", default=[],
                    metavar=("LABEL", "EXPERIMENT", "RUN_DIR"),
                    help="Extra run exported without official metrics (threshold pilot)")
    ap.add_argument("--slurm_logs", nargs=3, action="append", default=[],
                    metavar=("GROUP", "GLOB", "NAME_REGEX"),
                    help="e.g. cifar100_genA_s43 '/project/gslurm-v2c100-*.out' "
                         "'^gslurm-v2c100-(.+)-(\\d+)\\.out$'")
    a = ap.parse_args()

    out = Path(a.out)
    (out / "candidates").mkdir(parents=True, exist_ok=True)
    metrics_root = Path(a.metrics_root) if a.metrics_root else None
    jobs = []
    for label, root, prefix, seed in a.group:
        runs = discover(Path(root), prefix, int(seed))
        print(f"[{label}] {len(runs)} runs: {', '.join(e for e, _ in runs)}", flush=True)
        jobs += [(label, exp, path, _official(metrics_root, label)) for exp, path in runs]
    for label, exp, path in a.calibration:
        jobs.append((label, exp, Path(path), ({}, {}, {})))

    manifest: Dict[str, Any] = {"max_cycle": a.max_cycle, "runs": {}}
    run_rows, gen_rows = [], []
    for label, exp, path, official in jobs:
        run_id = f"{label}__{exp}"
        st = export_run(path, exp, a.max_cycle, official, out / "candidates" / f"{run_id}.csv")
        gen_rows += generation_rows(path, run_id, a.max_cycle)
        run_rows.append(run_row(path, run_id, label, exp, a.max_cycle))
        _copy(path / "kto_pipeline.log", out / "logs" / "pipeline" / f"{run_id}.log")
        _copy(path / "v2_config.json", out / "logs" / "configs" / f"{run_id}.json")
        for ts in sorted(path.parent.glob("outputs_*/trainer_state.json")):
            _copy(ts, out / "logs" / "trainer_state" / f"{run_id}.json")
        manifest["runs"][run_id] = st
        flag = "OK" if not st["check_failures"] else f"{len(st['check_failures'])} CHECK FAILURES"
        print(f"  {run_id:55s} gens {st['gens']:2d} cand {st['candidates']:5d} "
              f"official {st['official']:5d} graph {st['graph_novel']:5d} eval {st['evaluated']:5d} "
              f"stale {st['stale_files']} ({st['stale_evaluated']} evaluated) "
              f"acc_mismatch {st['acc_mismatch']}  {flag}", flush=True)
        for msg in st["check_failures"][:10]:
            print(f"      {msg}", flush=True)

    _write_csv(run_rows, out / "runs.csv", ["run_id", "group", "experiment", "generator",
                                             "gens_present", "gens_used", "gens_trained"])
    _write_csv(gen_rows, out / "generations.csv", ["run_id", "gen", "orig_gen"])
    for group, pattern, name_re in a.slurm_logs:
        files = [Path(p) for p in sorted(glob.glob(pattern))]
        counts = export_slurm_logs(files, name_re, group, out)
        manifest.setdefault("training_steps_logged", {}).update(counts)
        print(f"[slurm] {group}: {len(files)} logs, logged steps per run {counts}", flush=True)

    files = {}
    for f in sorted(p for p in out.rglob("*") if p.is_file() and p.name != "MANIFEST.json"):
        files[str(f.relative_to(out)).replace("\\", "/")] = {
            "bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    manifest["files"] = files
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    bad = [r for r, s in manifest["runs"].items() if s["check_failures"]]
    print(f"Wrote {out} ({len(files)} files); runs with check failures: {bad or 'none'}")


if __name__ == "__main__":
    main()
