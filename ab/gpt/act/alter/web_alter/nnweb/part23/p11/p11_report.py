"""P11 report (rules fixed in P11_protocol.md), printed once at the end. Usage: python3 p11_report.py SESSION_DIR [--confirm]
PRIMARY: every cell against R, Welch with Bonferroni intervals for all cells present except R (6 cells: 99.17%).
A cell "beats the record" if its lower bound > 0; +1 point if D >= 1.00, with confidence if the lower bound >= 1.00;
mean >= 98.17 reported. Architecture claims only from cells with the record's training (B3, S, CX, N); Rrec and Srec
are recipe (+ backbone) results.
PLANNED CONTRASTS (Welch 95%): S - B3 (pure backbone effect, one backbone each, same head and training);
(Srec - S) - (Rrec - R) (does the recipe help V2-S more than the record; normal interval); CX - B3; N - S (the LLM's
multi-scale design vs a plain head, both on V2-S).
--confirm (P11c): each cell against R, Welch 95%; "beats the record, replicated" if the lower bound > 0."""
import ast
import json
import math
import statistics as st
import sys
from pathlib import Path


V = Path(sys.argv[1]).expanduser()
CONF = "--confirm" in sys.argv


from p11_report_core import acc, welch  # noqa: E402  (same rules as p11_winners.py)


order = (V / "run_order.txt").read_text().split()
R, exc, err = {}, [], []
for run in order:
    vals = []
    for d in sorted((V / run / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])):
        a = acc(d)
        if a == "excluded":
            exc.append(f"{run}/{d.name}")
        elif a is not None:
            vals.append(a)
        if (d / "error.txt").is_file():
            err.append(f"{run}/{d.name}")
    R[run] = vals
NAMES = {"R": "record (B3 + B1 + fractal)", "Rrec": "record + 1-epoch recipe", "B3": "EfficientNet-B3 alone",
         "S": "EfficientNet-V2-S alone", "Srec": "V2-S alone + 1-epoch recipe", "CX": "ConvNeXt-Tiny alone",
         "N": "LLM design (P5 cand_1) on V2-S"}
print(f"P11{'c confirmation' if CONF else ''} report: one session, 1 epoch, CIFAR-10\n")
for run, v in R.items():
    print(f"  {run:5s} {NAMES[run]:32s} n={len(v):2d}" + (f" mean {st.mean(v):.2f} sd {st.stdev(v):.2f} min {min(v):.2f} max {max(v):.2f}" if len(v) > 1 else ""))
print(f"  training errors: {err or 'none'}; excluded: {exc or 'none'}")
cells = [c for c in order if c != "R" and len(R[c]) > 1]
if len(R["R"]) > 1 and cells:
    alpha = 0.05 if CONF else 0.05 / len(cells)
    print(f"\n{'Each cell vs R (Welch 95%)' if CONF else f'PRIMARY: each cell vs R (Welch, Bonferroni for {len(cells)}: {100 * (1 - alpha):.2f}% intervals)'}")
    for c in cells:
        d, lo, hi, _ = welch(R[c], R["R"], alpha)
        m = st.mean(R[c])
        kind = "recipe result" if c in ("Rrec", "Srec") else "architecture result"
        verdict = ("BEATS the record, replicated" if CONF else "BEATS the record") if lo > 0 else "not shown"
        print(f"  {c:5s} - R = {d:+.2f} [{lo:+.2f}, {hi:+.2f}] -> {verdict} ({kind}); +1: {'YES' if d >= 1 else 'NO'}, "
              f"with confidence: {'YES' if lo >= 1 else 'NO'}; mean {m:.2f} >= 98.17: {'YES' if m >= 98.17 else 'NO'}")
if not CONF:
    print("\nPLANNED CONTRASTS (95%):")
    for a, b, lab in (("S", "B3", "pure backbone effect"), ("CX", "B3", "ConvNeXt-Tiny vs B3"), ("N", "S", "LLM multi-scale design vs plain head on V2-S")):
        if len(R.get(a, [])) > 1 and len(R.get(b, [])) > 1:
            d, lo, hi, _ = welch(R[a], R[b], 0.05)
            print(f"  {a} - {b} = {d:+.2f} [{lo:+.2f}, {hi:+.2f}]  ({lab})")
    if all(len(R.get(c, [])) > 1 for c in ("Srec", "S", "Rrec", "R")):
        se = math.sqrt(sum(st.variance(R[c]) / len(R[c]) for c in ("Srec", "S", "Rrec", "R")))
        i = (st.mean(R["Srec"]) - st.mean(R["S"])) - (st.mean(R["Rrec"]) - st.mean(R["R"]))
        print(f"  (Srec - S) - (Rrec - R) = {i:+.2f} [{i - 1.96 * se:+.2f}, {i + 1.96 * se:+.2f}]  (recipe x backbone interaction)")

    # Amendment 1 (secondary, does not change PRIMARY): the recipe gain on the record, P11 as a replication of P4 B - A,
    # and pooled with it (inverse variance). P4: B - A = 97.07 - 96.80 = +0.27, se 0.0549 (Welch, 15 vs 15, sd 0.14/0.16).
    if len(R.get("Rrec", [])) > 1 and len(R["R"]) > 1:
        d, lo, hi, se = welch(R["Rrec"], R["R"], 0.05)
        print(f"\nSECONDARY (Amendment 1): Rrec - R = {d:+.2f} [{lo:+.2f}, {hi:+.2f}] (95%) -> P4's recipe gain "
              f"{'REPLICATED' if lo > 0 else 'not replicated'} in a second session")
        w1, w2 = 1 / se ** 2, 1 / 0.0549 ** 2
        pm, ps = (w1 * d + w2 * 0.27) / (w1 + w2), (w1 + w2) ** -0.5
        print(f"  pooled with P4 (B - A +0.27): {pm:+.2f} [{pm - 1.96 * ps:+.2f}, {pm + 1.96 * ps:+.2f}] (95%, two sessions; recipe result)")
