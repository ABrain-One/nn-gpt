"""Draw a forced-vs-originals run in the advisor's EpochStats figure (nn-gpt ab/gpt/util/data/EpochStats.py).

Uses the lab's own plot_epoch_stats unchanged; only the rows are built here. One x position per network
(5 forced models against 5 trainings of the unchanged original, same session), plus "all" = the 13 networks pooled.
Per position, exactly the statistics of EpochStats: valid rate with Wilson CI; mean accuracy with t 95% CI and best
model for original (grey) and forced (green / red); paired mean difference with t 95% CI; best-of-k difference with a
paired bootstrap CI (k = the smallest number of pairs, at most 5), and the observed best difference.
Pairs: forced job B<i> with original job B<i> (same network; the originals run was built from the forced run).
The original is our own re-training in the same session, not LEMUR's recorded accuracy.
Changes to the figure, made after drawing and only to wording: x axis "network" instead of "cycle"; the cumulative
"so far" lines are removed, because a running maximum across different networks has no meaning.

Usage (venv active):
  python ~/thesis_evidence/epochstats_plot.py --epochstats ~/thesis_evidence/EpochStats_upstream.py \
      --run ~/oracle/e2o --out ~/forced_vs_originals_epochstats.png
"""
import argparse
import importlib.util
import json
import statistics as st
from pathlib import Path

A = ["RegNet", "DenseNet", "SqueezeNet", "SwinTransformer", "DPN107"]
B = ["ResNet", "AlexNet", "VGG", "ShuffleNet", "MobileNetV2", "DPN68", "DPN131", "BagNet"]
SHORT = {"SwinTransformer": "Swin", "MobileNetV2": "MobNetV2", "ShuffleNet": "Shuffle", "SqueezeNet": "Squeeze"}


def load(run):
    out = {}
    for line in (run / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        f = run / "synth_nn" / f"B{r['B']}" / "eval_info.json"
        acc = json.loads(f.read_text())["eval_results"]["accuracy"] if r.get("code") and f.exists() else None
        out[int(r["B"])] = (r["nn"].split("-")[0], acc)
    return out


def row(es, x, forced, orig, label):
    """forced, orig: lists of (B, acc or None) for the same B numbers."""
    om = dict(orig)
    gen = [a for _, a in forced if a is not None]
    base = [a for a in om.values() if a is not None]
    pairs = [(om[b], a) for b, a in forced if a is not None and om.get(b) is not None]
    p, lo, hi = es.wilson_ci(len(gen), len(forced))
    g, o = es.mean_ci(gen), es.mean_ci(base)
    d = es.mean_ci([a - b for b, a in pairs])
    return {"epoch": x, "label": label, "models_generated": len(forced), "models_valid": len(gen),
            "valid_rate": p, "valid_rate_ci_low": lo, "valid_rate_ci_high": hi,
            "accuracy_mean": g["mean"], "accuracy_ci_low": g["ci_low"], "accuracy_ci_high": g["ci_high"],
            "accuracy_max": g["max"], "accuracy_n": g["n"],
            "baseline_accuracy_mean": o["mean"], "baseline_accuracy_ci_low": o["ci_low"],
            "baseline_accuracy_ci_high": o["ci_high"], "baseline_accuracy_max": o["max"], "baseline_accuracy_n": o["n"],
            "baseline_seeds": [{"nn": label, "dataset": "cifar-10", "baseline_accuracy": b, "accuracy": a}
                               for b, a in pairs],
            "datasets": ["cifar-10"], "paired_n": d["n"], "mean_improvement": d["mean"],
            "improvement_ci_low": d["ci_low"], "improvement_ci_high": d["ci_high"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochstats", required=True, help="path to the lab's EpochStats.py")
    ap.add_argument("--run", required=True, help="folder with forced/ and originals/ (retrain_exp output)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Llama-3.3-70B-Instruct-FP8-Dynamic")
    ap.add_argument("--script", default="forced_alter")
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("EpochStats", Path(a.epochstats).expanduser())
    es = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(es)
    run = Path(a.run).expanduser()
    F, O = load(run / "forced"), load(run / "originals")

    nets = A + B
    rows, names, pooled_f, pooled_o = [], [], [], []
    for i, nn in enumerate(nets):
        fb = sorted((b, acc) for b, (n, acc) in F.items() if n == nn)
        ob = sorted((b, acc) for b, (n, acc) in O.items() if n == nn)
        if not fb or not ob:
            print(f"missing {nn}: forced {len(fb)}, originals {len(ob)}")
            continue
        rows.append(row(es, len(rows), fb, ob, nn))
        names.append(SHORT.get(nn, nn) + (" (A)" if nn in A else ""))
        pooled_f += fb
        pooled_o += ob
    rows.append(row(es, len(rows), pooled_f, pooled_o, "all"))
    names.append(f"ALL {len(names)}")

    # wording only: x axis is a network, not a fine-tuning cycle
    es.AXIS_LABEL = "network: 5 forced models vs 5 trainings of the unchanged original (A = network-specific change, others SiLU)"
    es._cumulative_pairs = lambda rs: [[] for _ in rs]          # no "pooled so far" across networks
    es.NOTE_LINES = es.NOTE_LINES[:-1] + (
        "Fixing $k={k}$ enables fair comparison across networks with different numbers of valid models. "
        "ALL pools the 13 networks; its intervals treat the 64 pairs as independent "
        "(the pre-registered network-level test is in the report).",)

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    real_save = Figure.savefig

    def save(fig, *args, **kw):
        for ax in fig.axes:
            for ln in list(ax.lines):
                if "so far" in str(ln.get_label()):
                    ln.remove()
            if ax.get_legend() is not None:
                hs, ls = ax.get_legend_handles_labels()
                keep = [(h, l) for h, l in zip(hs, ls) if "so far" not in l]
                ax.legend([h for h, _ in keep], [l for _, l in keep], loc="best", ncol=2, fontsize=7)
            ax.set_title(ax.get_title().replace("per cycle", "per network"))
            if ax.get_xlabel() == es.AXIS_LABEL:
                ax.set_xticks(range(len(names)))
                ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
        for t in fig.texts:
            s = t.get_text().replace("each cycle", "each network").replace("across cycles", "across networks")
            if "Pooled so far" in s:                      # that line is removed above
                s = s[:s.index("Pooled so far") - 1].rstrip()
            t.set_text(s)
        top = fig.axes[0]
        lo, hi = top.get_ylim()
        top.set_ylim(lo, hi + 0.12 * (hi - lo))            # room for the n/N labels under the title
        for ax in fig.axes:                                 # "ALL" is pooled, not one more network
            ax.axvline(len(names) - 1.5, color="#888888", linestyle=":", linewidth=1.0, zorder=1)
        return real_save(fig, *args, **kw)

    Figure.savefig = save
    out = Path(a.out).expanduser()
    cfg = out.parent / "epochstats_run_config"
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "run_config.json").write_text(json.dumps({
        "base_model_name": a.model, "script": a.script, "task": "img-classification", "dataset": "cifar-10",
        "training": {"temperature": 0.6, "top_k": 50, "top_p": 0.95, "max_new_tokens": 8192, "num_train_epochs": 2}}))
    es.plot_epoch_stats(rows, out, base_dir=cfg)
    print(f"saved {out}")
    for nm, r in zip(names, rows):
        print(f"  {nm:14s} valid {r['models_valid']}/{r['models_generated']}  forced mean {r['accuracy_mean']:.4f} "
              f"max {r['accuracy_max']:.4f}  original mean {r['baseline_accuracy_mean']:.4f} "
              f"max {r['baseline_accuracy_max']:.4f}  paired mean diff {r['mean_improvement']:+.4f}")


if __name__ == "__main__":
    main()
