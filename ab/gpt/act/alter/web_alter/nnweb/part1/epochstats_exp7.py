"""Exp 7 in the advisor's EpochStats figure. Reuses load() and row() of epochstats_plot.py and the lab's EpochStats.py
unchanged; only the networks, their order and the wording differ from the step 3c figure.
Phase 2 (default, --gen candidates --run ~/exp7_v): per candidate network, 5 trainings of the verified candidate against
5 new trainings of its original, same session; pairs by B (exp7_select.py builds both runs with the same B).
Phase 1 (--gen qwen --run ~/exp7_d): per network, the 5 free Qwen models against 5 trainings of the original.
Networks are ordered by the paired mean difference, largest first. R = the candidate has 11,173,962 parameters (the
size of a CIFAR-10 ResNet-18; from exp7_report.py).
Usage (venv active):
  python ~/thesis_evidence/epochstats_exp7.py --run ~/exp7_v --gen candidates --out ~/exp7_phase2_epochstats.png
  python ~/thesis_evidence/epochstats_exp7.py --run ~/exp7_d --gen qwen --out ~/exp7_phase1_epochstats.png
"""
import argparse
import importlib.util
import json
from pathlib import Path

R18 = {"DPN68", "DPN107", "DPN131", "FractalNet", "ICNet", "SqueezeNet"}
SHORT = {"SwinTransformer": "Swin", "MobileNetV2": "MobNetV2", "MobileNetV3": "MobNetV3", "ShuffleNet": "Shuffle",
         "SqueezeNet": "Squeeze", "EfficientNet": "EffNet", "VisionTransformer": "ViT", "FractalNet": "Fractal",
         "ComplexNet": "Complex", "BayesianNet": "Bayesian", "InceptionV3": "IncV3"}


def mod(name, path):
    spec = importlib.util.spec_from_file_location(name, Path(path).expanduser())
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochstats", default="~/thesis_evidence/EpochStats_upstream.py")
    ap.add_argument("--plot", default="~/thesis_evidence/epochstats_plot.py")
    ap.add_argument("--run", required=True)
    ap.add_argument("--gen", required=True, choices=["candidates", "qwen"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    es, ep = mod("EpochStats", a.epochstats), mod("epochstats_plot", a.plot)
    run = Path(a.run).expanduser()
    G, O = ep.load(run / a.gen), ep.load(run / "originals")
    rows, pg, po = [], [], []
    for nn in sorted({n for n, _ in G.values()}):
        gb = sorted((b, acc) for b, (n, acc) in G.items() if n == nn)
        ob = sorted((b, acc) for b, (n, acc) in O.items() if n == nn)
        if not ob:
            print(f"missing originals: {nn}")
            continue
        rows.append(ep.row(es, 0, gb, ob, nn))
        pg, po = pg + gb, po + ob
    rows.sort(key=lambda r: -(r["mean_improvement"] if r["mean_improvement"] is not None else -1e9))
    rows.append(ep.row(es, 0, pg, po, "all"))
    for i, r in enumerate(rows):
        r["epoch"] = i
    tag = " (R)" if a.gen == "candidates" else ""
    names = [SHORT.get(r["label"], r["label"]) + (tag if r["label"] in R18 else "") for r in rows[:-1]]
    names.append(f"ALL {len(names)}")
    if a.gen == "candidates":
        es.AXIS_LABEL = "network with a candidate: verified candidate vs original, 5 trainings each (R = ResNet-18-sized)"
        pooled = f"ALL pools the {len(names) - 1} candidate networks; the pre-registered test over all 27 networks is in the report."
    else:
        es.AXIS_LABEL = "network: 5 free Qwen models vs 5 trainings of the unchanged original, phase 1 (before verification)"
        pooled = (f"ALL pools the {len(names) - 1} networks; its intervals treat the pairs as independent. k is set to 2 "
                  "(ViT has 1 valid model, so its best-of-2 is its single pair).")
        es._common_k = lambda rows, cap=None: 2
    es._cumulative_pairs = lambda rs: [[] for _ in rs]
    es.NOTE_LINES = es.NOTE_LINES[:-1] + ("Fixing $k={k}$ enables fair comparison across networks with different "
                                          "numbers of valid models. " + pooled,)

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
            if "Pooled so far" in s:
                s = s[:s.index("Pooled so far") - 1].rstrip()
            t.set_text(s)
        top = fig.axes[0]
        lo, hi = top.get_ylim()
        top.set_ylim(lo, hi + 0.12 * (hi - lo))
        for ax in fig.axes:
            ax.axvline(len(names) - 1.5, color="#888888", linestyle=":", linewidth=1.0, zorder=1)
        return real_save(fig, *args, **kw)

    Figure.savefig = save
    out = Path(a.out).expanduser()
    cfg = out.parent / "epochstats_run_config_exp7"
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "run_config.json").write_text(json.dumps({
        "base_model_name": "Qwen3.6-27B-GPTQ-4bit", "script": "edit_fewshot, Exp 7 find-and-verify",
        "task": "img-classification", "dataset": "cifar-10",
        "training": {"temperature": 0.6, "top_k": 50, "top_p": 0.95, "max_new_tokens": 4096, "num_train_epochs": 2}}))
    es.plot_epoch_stats(rows, out, base_dir=cfg)
    print(f"saved {out}")
    for nm, r in zip(names, rows):
        f = lambda v: f"{v:.4f}" if v is not None else "  -   "
        print(f"  {nm:16s} valid {r['models_valid']}/{r['models_generated']}  gen mean {f(r['accuracy_mean'])} "
              f"max {f(r['accuracy_max'])}  original mean {f(r['baseline_accuracy_mean'])} "
              f"max {f(r['baseline_accuracy_max'])}  paired mean diff {f(r['mean_improvement'])}")


if __name__ == "__main__":
    main()
