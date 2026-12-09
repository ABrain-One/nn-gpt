"""Shared loading and Welch for p11_report.py and p11_winners.py (same rules)."""
import ast, json, math, statistics as st
from pathlib import Path
from scipy_free_t import tq


def acc(d):
    f = d / "eval_info.json"
    if not f.is_file():
        return None
    p = json.loads(f.read_text())["eval_args"]["prm"]
    p = p if isinstance(p, dict) else ast.literal_eval(p)
    over = json.loads((d / "prm_override.json").read_text())
    return p["accuracy"] * 100 if all(p.get(k) == v for k, v in over.items()) else "excluded"


def load(V):
    out = {}
    for run in (Path(V) / "run_order.txt").read_text().split():
        out[run] = [a for a in (acc(d) for d in sorted((Path(V) / run / "synth_nn").glob("B*"), key=lambda p: int(p.name[1:])))
                    if a is not None and a != "excluded"]
    return out


def welch(a, b, alpha):
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1
    d = st.mean(a) - st.mean(b)
    t = tq(alpha, df)
    return d, d - t * se, d + t * se, se
