"""Check sections 4-11 of the Thesis Complete Reference (Exp 1-3 at 1 epoch, web v2, web v3, .57 originals) against the
raw run folders on this machine (read-only). Needs verify_docs.py next to it. Pairs are matched by job index B.
Usage (venv active): python ~/thesis_evidence/verify_old.py | tee ~/verify_old_$(hostname).txt
"""
import json
import re
import socket
import statistics as st
import subprocess
from pathlib import Path

import verify_docs as v

H = Path.home()
chk, out = v.chk, v.out


def rows_by_b(run):
    return {r["B"]: r for r in v.load(run)}


def pairs(bdir, wdir):
    b, w = rows_by_b(bdir), rows_by_b(wdir)
    return [(b[k], w[k]) for k in sorted(b) if k in w and b[k]["nn"] == w[k]["nn"]]


def per_net(ps, f):
    g = {}
    for x, y in ps:
        val = f(x, y)
        if val is not None:
            g.setdefault(x["nn"], []).append(val)
    return g


def wilcoxon_p(d):
    try:
        from scipy.stats import wilcoxon
        return wilcoxon(d).pvalue
    except Exception:
        return None


def exp_block(tag, bdir, wdir, doc):
    ps = pairs(bdir, wdir)
    nb, nw = sum(x["acc"] is not None for x, _ in ps), sum(y["acc"] is not None for _, y in ps)
    chk(f"{tag}: jobs per arm", doc["jobs"], len(ps))
    chk(f"{tag}: trained base / web", doc["trained"], f"{nb}/{nw}")
    succ = per_net(ps, lambda x, y: ((x["acc"] is not None) * 1, (y["acc"] is not None) * 1))
    rb = {k: st.mean(a for a, _ in s) for k, s in succ.items()}
    rw = {k: st.mean(b for _, b in s) for k, s in succ.items()}
    chk(f"{tag}: success rate per network base / web", doc["rates"], f"{st.mean(rb.values()):.2f}/{st.mean(rw.values()):.2f}")
    sd_ = [rw[k] - rb[k] for k in rb]
    up, dn = sum(x > 1e-9 for x in sd_), sum(x < -1e-9 for x in sd_)
    chk(f"{tag}: networks web succeeds more / less", doc["succ"], f"{up}/{dn}")
    if "succ_eq" in doc:
        chk(f"{tag}: networks with equal success", doc["succ_eq"], len(sd_) - up - dn)
    chk(f"{tag}: success sign p", doc["succ_p"], round(v.sign_p(min(up, dn), up + dn), 3), 0.0015)
    acc = per_net(ps, lambda x, y: y["acc"] - x["acc"] if x["acc"] is not None and y["acc"] is not None else None)
    nm = {k: st.mean(vv) for k, vv in acc.items()}
    d = [round(x, 6) for x in nm.values()]
    up, dn = sum(x > 0 for x in d), sum(x < 0 for x in d)
    lo, hi = v.boot(d)
    chk(f"{tag}: accuracy mean of network means", doc["acc"], round(st.mean(d), 2), 0.005)
    chk(f"{tag}: accuracy CI", doc["ci"], f"{lo:+.1f} to {hi:+.1f}")
    chk(f"{tag}: networks web more / less accurate", doc["accud"], f"{up}/{dn}")
    chk(f"{tag}: accuracy sign p", doc["acc_p"], round(v.sign_p(min(up, dn), up + dn), 2), 0.005)
    if "flip" in doc:
        chk(f"{tag}: accuracy sign-flip p", doc["flip"], round(v.flip_p(d), 2), 0.01)
    chk(f"{tag}: SD of network means", doc["sd"], round(st.stdev(d), 1), 0.05)
    if "best" in doc:
        bb = per_net(ps, lambda x, y: x["acc"])
        bw = per_net(ps, lambda x, y: y["acc"])
        common = [k for k in bb if k in bw]
        dd = [max(bw[k]) - max(bb[k]) for k in common]
        up, dn = sum(x > 0 for x in dd), sum(x < 0 for x in dd)
        chk(f"{tag}: best model per network web higher / lower", doc["best"], f"{up}/{dn}")
        chk(f"{tag}: best model sign p", doc["best_p"], round(v.sign_p(min(up, dn), up + dn), 2), 0.005)
    n10 = sum(x["acc"] is not None and y["acc"] is None for x, y in ps)
    n01 = sum(x["acc"] is None and y["acc"] is not None for x, y in ps)
    chk(f"{tag}: pooled McNemar p", doc["mcn"], round(v.sign_p(min(n10, n01), n10 + n01), 3), doc.get("mcn_tol", 0.0015))
    pd_ = [y["acc"] - x["acc"] for x, y in ps if x["acc"] is not None and y["acc"] is not None]
    chk(f"{tag}: pooled pairs both trained, mean", doc["pooled"], f"{len(pd_)} pairs, {st.mean(pd_):+.2f}")
    wp = wilcoxon_p(pd_)
    chk(f"{tag}: pooled Wilcoxon p", doc["wil"], None if wp is None else round(wp, 3), 0.0015)
    return ps, nm, acc


def exp1():
    R = H / "web_alter_runs"
    exp_block("Exp 1 (repaired)", R / "exp1_base_rep", R / "exp1_web_rep",
              dict(jobs=145, trained="52/36", rates="0.36/0.25", succ="5/13", succ_p=0.096, acc=-2.65, ci="-7.1 to +1.9",
                   accud="6/7", acc_p=1.0, sd=8.7, mcn=0.033, pooled="19 pairs, -4.75", wil=0.10, mcn_tol=0.0015))
    ps = pairs(R / "exp1_base", R / "exp1_web")
    nb, nw = sum(x["acc"] is not None for x, _ in ps), sum(y["acc"] is not None for _, y in ps)
    n10 = sum(x["acc"] is not None and y["acc"] is None for x, y in ps)
    n01 = sum(x["acc"] is None and y["acc"] is not None for x, y in ps)
    chk("Exp 1 before import repair: trained base / web", "34/29", f"{nb}/{nw}")
    chk("Exp 1 before import repair: McNemar p", 0.54, round(v.sign_p(min(n10, n01), n10 + n01), 2), 0.005)
    rep = pairs(R / "exp1_base_rep", R / "exp1_web_rep")
    for nn, doc in (("AirNext", "base 3, web 0 (web: 3 error, 2 low_acc)"), ("DarkNet", "base 2, web 2")):
        b = [x for x, _ in rep if x["nn"] == nn]
        w = [y for _, y in rep if y["nn"] == nn]
        low = sum("too low" in y["err"] for y in w if y["acc"] is None)
        got = f"base {sum(x['acc'] is not None for x in b)}, web {sum(y['acc'] is not None for y in w)}"
        if nn == "AirNext":
            got += f" (web: {sum(y['acc'] is None for y in w) - low} error, {low} low_acc)"
        chk(f"Exp 1: {nn}", doc, got)


def exp2():
    R = H / "web_alter_runs_exp2"
    runs = sorted(p.name for p in R.iterdir() if (p / "results.jsonl").exists())
    print("Exp 2 run folders:", runs, flush=True)
    bs = [r for r in runs if "base" in r and not re.search("test|tmp|smoke|old", r)]
    ws = [r for r in runs if "web" in r and not re.search("test|tmp|smoke|old", r)]
    if len(bs) != 1 or len(ws) != 1:
        return out("SKIP", "Exp 2", "-", f"cannot pick one base and one web run from {runs}")
    print(f"Exp 2 uses {bs[0]} vs {ws[0]}", flush=True)
    ps, _, _ = exp_block("Exp 2", R / bs[0], R / ws[0],
                         dict(jobs=270, trained="222/190", rates="0.82/0.70", succ="1/10", succ_p=0.012, acc=2.69,
                              ci="-0.3 to +5.9", accud="15/7", acc_p=0.13, sd=7.5, best="11/13", best_p=0.84, mcn=0.001,
                              mcn_tol=0.001, pooled="184 pairs, +2.60", wil=0.017))
    nocode = sum(not z["code"] for x, y in ps if x["nn"] in ("InceptionV3", "MaxVit", "SwinTransformer") for z in (x, y))
    chk("Exp 2: jobs without code for InceptionV3, MaxVit, SwinTransformer", "30 of 30 (per arm)",
        f"{nocode} of {2 * sum(1 for x, _ in ps if x['nn'] in ('InceptionV3', 'MaxVit', 'SwinTransformer'))} (both arms)")


def exp3_final():
    R = H / "web_alter_runs_exp3"
    if not (R / "staged_base_final").exists():
        return out("SKIP", "Exp 3 final", "-", "staged_base_final not on this machine")
    exp_block("Exp 3 final", R / "staged_base_final", R / "staged_web_final",
              dict(jobs=270, trained="236/231", rates="0.87/0.86", succ="6/6", succ_eq=15, succ_p=1.0, acc=1.13,
                   ci="-0.3 to +2.8", accud="16/9", acc_p=0.23, flip=0.18, sd=4.0, best="15/12", best_p=0.70, mcn=0.50,
                   mcn_tol=0.005, pooled="216 pairs, +0.85", wil=0.038))
    ps = pairs(R / "staged_base_final", R / "staged_web_final")
    acc = per_net(ps, lambda x, y: y["acc"] - x["acc"] if x["acc"] is not None and y["acc"] is not None else None)
    for nn, doc in (("RegNet", 5.28), ("ConvNeXt", -1.72)):
        chk(f"Exp 3 final {nn}", doc, round(st.mean(acc[nn]), 2) if nn in acc else None, 0.005)


def exp3_pre():
    R = H / "web_alter_runs_exp3"
    b, w = R / "staged_base", R / "staged_web"
    ps = pairs(b, w)
    fails = sum(z["acc"] is None for x, y in ps for z in (x, y))
    chk("Exp 3 before re-run: failures (both arms)", 82, fails)
    errs = [z for x, y in ps for z in (x, y) if z["acc"] is None]
    out("INFO", "Exp 3 before re-run: failure kinds", "OOM 11 pairs, GoogLeNet 18, GELU inplace 8, BayesianNet time limit 17 of 20",
        f"out of memory {sum('out of memory' in z['err'].lower() for z in errs)}, GoogLeNet {sum(z['nn'] == 'GoogLeNet' for z in errs)}, "
        f"inplace {sum('inplace' in z['err'] for z in errs)}, BayesianNet time limit "
        f"{sum(z['nn'] == 'BayesianNet' and 'LearnTime' in z['err'] for z in errs)} of {sum(z['nn'] == 'BayesianNet' for x, y in ps for z in (x, y))}, "
        f"no code {sum(not z['code'] for z in errs)}")
    acc = per_net(ps, lambda x, y: y["acc"] - x["acc"] if x["acc"] is not None and y["acc"] is not None else None)
    nm = {k: st.mean(vv) for k, vv in acc.items()}
    chk("Exp 3 before re-run: accuracy mean of network means (audit: +1.23)", 1.23, round(st.mean(nm.values()), 2), 0.005)
    med = {k: st.median(vv) for k, vv in acc.items()}
    up, dn = sum(x > 0 for x in med.values()), sum(x < 0 for x in med.values())
    chk("Exp 3 before re-run: network medians (8.5)", "+1.64 (14/11)", f"{st.mean(med.values()):+.2f} ({up}/{dn})")
    succ = per_net(ps, lambda x, y: ((y["acc"] is not None) * 1) - ((x["acc"] is not None) * 1))
    sm = [st.mean(vv) for vv in succ.values()]
    chk("Exp 3 before re-run: networks web succeeds more / less (18.2 says 8 vs 7)", "8/7",
        f"{sum(x > 1e-9 for x in sm)}/{sum(x < -1e-9 for x in sm)}")
    for nn, doc in (("RegNet", 5.40), ("ConvNeXt", -0.55)):
        chk(f"Exp 3 before re-run {nn}", doc, round(nm[nn], 2) if nn in nm else None, 0.005)
    used_b = {y["B"] for _, y in ps if y["used"]}
    chk("Exp 3: web plans that used the note", "47/270", f"{len(used_b)}/{len(ps)}")
    used_nets = sorted({y["nn"] for _, y in ps if y["used"]})
    cnt = {n: sum(y["used"] for _, y in ps if y["nn"] == n) for n in used_nets}
    chk("Exp 3: networks and plans using the note", "AlexNet 10, FractalNet 10, InceptionV3 10, RegNet 10, UNet2D 1, VGG 6",
        ", ".join(f"{k} {cnt[k]}" for k in used_nets))
    for label, sel, doc in (("note used", True, "38 pairs, 6 networks, +2.81 (median +4.48), success 0.87/0.94"),
                            ("note not used", False, "170 pairs, 21 networks, +0.53 (median +0.24), success 0.83/0.84")):
        g = [(x, y) for x, y in ps if y["used"] == sel]
        dd = [y["acc"] - x["acc"] for x, y in g if x["acc"] is not None and y["acc"] is not None]
        nets = len({x["nn"] for x, y in g if x["acc"] is not None and y["acc"] is not None})
        if not dd:
            out("SKIP", f"9.1 {label}", doc, "no pairs")
            continue
        sw, sb = st.mean((y["acc"] is not None) * 1 for _, y in g), st.mean((x["acc"] is not None) * 1 for x, _ in g)
        chk(f"9.1 {label}", doc, f"{len(dd)} pairs, {nets} networks, {st.mean(dd):+.2f} (median {st.median(dd):+.2f}), success {sw:.2f}/{sb:.2f}")
    sub = [nm[k] for k in used_nets if k in nm]
    if not sub:
        return out("SKIP", "7.3 subgroup", "-", "no note-using networks")
    up = sum(x > 0 for x in sub)
    rest = [nm[k] for k in nm if k not in used_nets]
    chk("7.3 subgroup: note-using networks", "median +3.0, 5 of 6 ahead, p 0.22; elsewhere +0.25",
        f"median {st.median(sub):+.1f}, {up} of {len(sub)} ahead, p {v.sign_p(min(up, len(sub) - up), len(sub)):.2f}; "
        f"elsewhere median {st.median(rest):+.2f}, mean {st.mean(rest):+.2f}")
    tb = {k: sum(x["acc"] is not None for x, _ in ps if x["nn"] == k) for k in nm}
    tw = {k: sum(y["acc"] is not None for _, y in ps if y["nn"] == k) for k in nm}
    for nn, doc in (("RegNet", "+5.4, 8 of 9 pairs better"), ("InceptionV3", "+3.3, web failed 4 of 10, base 1"),
                    ("MNASNet", "-5.4, 4 of 4 pairs worse"), ("MaxVit", "+14.8, web trained 4 of 10, 4 pairs"),
                    ("MobileNetV3", "+3.9, median about -0.3"), ("SwinTransformer", "-5.0, median about -0.1"),
                    ("DPN68", "+7.5")):
        a = acc.get(nn)
        if not a:
            out("SKIP", f"9.3 {nn}", doc, "no pairs")
            continue
        chk(f"9.3 {nn}", doc, f"{st.mean(a):+.1f}, {sum(x > 0 for x in a)} of {len(a)} pairs better, median {st.median(a):+.1f}, "
                              f"web trained {tw[nn]} of 10, base {tb[nn]} of 10")


def rerun(machine_label):
    R = H / "web_alter_runs_exp3"
    if not (R / "rerun_oom").exists():
        return out("SKIP", "re-run", "-", "rerun_oom missing")
    for arm in ("staged_base", "staged_web"):
        orig, rr = rows_by_b(R / arm), rows_by_b(R / "rerun_oom" / arm)
        oom = [k for k in rr if orig.get(k) and orig[k]["acc"] is None]
        part = [k for k in rr if orig.get(k) and orig[k]["acc"] is not None]
        trained = sum(rr[k]["acc"] is not None for k in oom)
        diffs = [rr[k]["acc"] - orig[k]["acc"] for k in part if rr[k]["acc"] is not None]
        out("INFO", f"7.3 re-run on this machine ({machine_label}), {arm}",
            "official .57: OOM jobs trained base 6, web 8; 10 partners all lower, -0.3 to -5.6, mean -2.1, SD 2.0",
            f"re-run jobs {len(rr)}: failed before {len(oom)}, trained now {trained}; partners {len(part)}, diffs "
            f"{sorted(round(x, 1) for x in diffs)}")


def notes_words():
    n = json.loads((H / "web_alter_runs/extra_info_v1/extra_info.json").read_text())
    wc = sorted(len(t.split()) for t in n.values())
    chk("4.4 median words per v1 note (29 notes)", 11, st.median(wc), 0.5)


def git_and_files():
    repo = H / "nn-gpt"
    for c in ("4541dae8", "70163f61", "ebb4bd73", "9969b039", "facf14a3"):
        r = subprocess.run(["git", "-C", str(repo), "cat-file", "-t", c], capture_output=True, text=True)
        chk(f"commit {c} exists", "commit", r.stdout.strip() or r.stderr.strip()[:60])
    chk("webv2/build.py md5 (v2h)", "a88aa7af94767ba45ff6972c1b758855",
        v.md5(repo / "ab/gpt/util/knowledge/webv2/build.py"))
    for f, m in (("network_level.py", "123bfb5e6b278620c3d674b10583cfa6"), ("web_use.py", "21f365bd257982ecc435ff54e4f75c16"),
                 ("plans_compare.py", "8fef21c75044c269a3ed5704d56c000c"), ("same_plan_noise.py", "30e18592c88fa487a2c1b62519c895c3")):
        if (H / "thesis_evidence" / f).exists():
            chk(f"md5 {f}", m, v.md5(H / "thesis_evidence" / f))
    for run in sorted((H / "web_v2_pilot").glob("*/report.txt")) if (H / "web_v2_pilot").exists() else []:
        print(f"\n--- 10.3 {run} ---\n" + run.read_text()[-1500:], flush=True)


def v3_and_originals_57():
    P = H / "pilot5_runs"
    for name in ("v3_sugg_web_v3a", "v3_sugg_self_v3a", "v3_sugg_web_v3b", "v3_sugg_self_v3b", "v3c_sugg_web", "v3c_sugg_self"):
        f = P / name / "sugg.json"
        if f.exists():
            s = json.loads(f.read_text())
            keys = sorted(k.split("-")[0] for k, val in s.items() if val) if isinstance(s, dict) else s
            out("INFO", f"14 {name}: networks with a suggestion",
                {"v3_sugg_web_v3a": "0 of 7", "v3_sugg_web_v3b": "3 of 7 (AlexNet, MobileNetV2, VisionTransformer)",
                 "v3_sugg_self_v3b": "7 of 7", "v3c_sugg_web": "3 of 27 (ShuffleNet, UNet2D, VisionTransformer)",
                 "v3c_sugg_self": "24 of 27"}.get(name, "-"), f"{len(keys)}: {keys}")
        else:
            out("INFO", f"14 {name}", "-", f"no sugg.json; files: {sorted(p.name for p in (P / name).iterdir())[:8] if (P / name).exists() else 'missing'}")
    one, two = v.mean_by_nn(v.load(P / "exp3_originals")), v.mean_by_nn(v.load(P / "e2_exp3_originals"))
    g = {k: two[k] - one[k] for k in two if k in one}
    lo, hi = min(g, key=g.get), max(g, key=g.get)
    chk("12 originals .57 1->2 epochs: mean gain", "10.7 (first count)", f"{st.mean(g.values()):.1f} over {len(g)} networks")
    out("INFO", "12 originals .57: range and negatives", "-",
        f"{lo} {g[lo]:+.1f} .. {hi} {g[hi]:+.1f}; not positive: {[k for k, x in g.items() if x <= 0]}")


def main():
    host = socket.gethostname()
    v.section(f"older sections on {host}")
    fns = [git_and_files, notes_words]
    if (H / "web_alter_runs/exp1_base_rep").exists():
        fns.append(exp1)
    if (H / "web_alter_runs_exp2").exists():
        fns.append(exp2)
    if (H / "web_alter_runs_exp3/staged_base").exists():
        fns += [exp3_pre, exp3_final, lambda: rerun(host)]
    if (H / "pilot5_runs").exists():
        fns.append(v3_and_originals_57)
    for f in fns:
        v.guard(f)
    print(f"\nSUMMARY: OK {v.N_OK} | DIFF {v.N_DIFF} | SKIP {v.N_SKIP}  (INFO lines are for reading, not counted)")


if __name__ == "__main__":
    main()
