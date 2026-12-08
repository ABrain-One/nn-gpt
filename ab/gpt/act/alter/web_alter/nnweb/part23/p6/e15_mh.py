"""MinHash code similarity for E15 (stdlib + numpy). Code is reduced to its tokens (comments, strings and blank lines
dropped), shingled into 7-token windows (as LEMUR's code_minhash_signature, shingle_n=7), and signed with 128 hash
functions; the share of equal signature entries estimates the Jaccard similarity of the shingle sets."""
import hashlib
import io
import tokenize

import numpy as np

NPERM, SHINGLE, P = 128, 7, (1 << 61) - 1
_rng = np.random.default_rng(20261118)
A = _rng.integers(1, P - 1, NPERM, dtype=np.uint64)
B = _rng.integers(0, P - 1, NPERM, dtype=np.uint64)


def tokens(code):
    out = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(code).readline):
            if t.type in (tokenize.COMMENT, tokenize.STRING, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
                          tokenize.DEDENT, tokenize.ENDMARKER):
                continue
            out.append(t.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        out = code.split()
    return out


def signature(code):
    t = tokens(code)
    sh = {" ".join(t[i:i + SHINGLE]) for i in range(max(1, len(t) - SHINGLE + 1))}
    h = np.array([int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little") % P for s in sh],
                 dtype=np.uint64)
    # (a*h + b) mod P with 61-bit operands: use Python ints via object arrays to avoid overflow
    hv = h.astype(object)
    sig = np.array([min((int(a) * hv + int(b)) % P) for a, b in zip(A, B)], dtype=np.uint64)
    return sig


def similarity(sig, sigs):
    """Estimated Jaccard of sig against each row of sigs (2-D array)."""
    return (sigs == sig[None, :]).mean(axis=1)
