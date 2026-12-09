"""P9 donor pool (no LLM, no training; reads the installed NN Dataset). Usage (nn-gpt venv): python p9_pool.py OUT.json
Fixed rule: CIFAR-10 networks with an epoch-1 accuracy; family = the name without a trailing -<32 hex> id; excluded: the
record's and the library's families (rl-bb-init, rl-back-init, l2, l2-k3), the prefixes web-/nnweb- (our own designs);
code between 1,000 and 15,000 characters. Families sorted by their best epoch-1 accuracy; greedily taken into the pool
if the best model's code similarity (p5_sim.py) to every pool member is below 0.50 (different networks), until 12."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p5_sim  # noqa: E402
import ab.nn.api as api  # noqa: E402

OUT = Path(sys.argv[1]).expanduser()
EXCL = {"rl-bb-init", "rl-back-init", "l2", "l2-k3"}
df = api.data(task="img-classification", dataset="cifar-10", metric="acc")
df = df[df.epoch == 1]
fam = lambda n: re.sub(r"-[0-9a-f]{32}$", "", n)
best = {}
for _, r in df.iterrows():
    n, code = r.nn, str(r.nn_code)
    f = fam(n)
    if f in EXCL or n.startswith(("web-", "nnweb-")) or not (1000 <= len(code) <= 15000):
        continue
    if f not in best or r.accuracy > best[f]["acc"]:
        best[f] = {"family": f, "nn": n, "acc": float(r.accuracy), "code": code.strip()}
pool, sh = [], []
for c in sorted(best.values(), key=lambda c: -c["acc"]):
    s = p5_sim.shingles(c["code"])
    if all(p5_sim.jaccard(s, t) < 0.50 for t in sh):
        pool.append(c)
        sh.append(s)
    if len(pool) == 12:
        break
OUT.write_text(json.dumps(pool, indent=1))
print(f"P9 pool: {len(pool)} families from {len(best)} eligible -> {OUT}")
for c in pool:
    print(f"  {c['acc'] * 100:6.2f}  {c['family'][:40]:40s} {len(c['code']):6d} chars")
