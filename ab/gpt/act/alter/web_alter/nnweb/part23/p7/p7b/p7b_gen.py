"""P7b generation (protocol P7_protocol.md, Amendment 2): = p7_gen.py (f2663b89, imported unchanged) plus one change:
when an answer changes supported_hyperparameters, train_setup or learn, those functions are replaced by the record's
own source (the training stays fixed, as the rule requires) and the design then goes through every other check as
before, instead of being rejected. Recorded in the attempt as "restored": true. If a protected function is missing,
the old rejection stays. Usage as p7_gen.py (--band ...)."""
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p7_gen as P  # noqa: E402  (parses --band, installs the P7 prompts, gate and run_job)

ef = P.ef
_orig_apply = ef.apply_answer
PROT_MSG = "supported_hyperparameters, train_setup or learn was changed"
RESTORED = {"n": 0}


def _spans(code):
    tree = ast.parse(code)
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ef.PROTECTED and node.name not in out:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            out[node.name] = (start, node.end_lineno, node.col_offset)
    return out


def restore(new, ref):
    """Replace the protected functions of `new` by the ones of `ref` (re-indented); None if not possible."""
    try:
        sn, sr = _spans(new), _spans(ref)
    except SyntaxError:
        return None
    if set(sn) != set(sr):
        return None
    nl, rl = new.splitlines(), ref.splitlines()
    for name, (a, b, col) in sorted(sn.items(), key=lambda t: -t[1][0]):
        ra, rb, rcol = sr[name]
        block = [(" " * col + ln[rcol:]) if ln.strip() else "" for ln in rl[ra - 1:rb]]
        nl[a - 1:b] = block
    out = "\n".join(nl) + "\n"
    return out if ef.protected_dump(out) == ef.protected_dump(ref) else None


def apply_answer_p7b(current, answer):
    new, err = _orig_apply(current, answer)
    if new is None and err and err.startswith(PROT_MSG):
        full = ef.parse_full(answer)
        cand = full if full else None
        if cand is None:
            return new, err
        fixed = restore(cand, current)
        if fixed is None:
            return new, err
        if fixed.strip() == current.strip():
            return None, "the edits change nothing"
        bad = ef.validate_model(fixed)
        if bad:
            return None, bad
        RESTORED["n"] += 1
        print(f"[p7b] training functions restored to the record's (#{RESTORED['n']})", flush=True)
        return fixed, None
    return new, err


ef.apply_answer = apply_answer_p7b

if __name__ == "__main__":
    print(f"[p7b] band {P.ARM} [{P.LO:.2f}, {P.HI:.2f}); thinking off; training functions restored instead of rejected",
          flush=True)
    ef.main()
