"""Exact novelty check with NN Dataset's own architecture identity (ab.nn.util.ArchUID).

For each given model file: its ArchUID (WL hash of the source graph, as nn-dataset's
Util.uuid4 and nn-gpt's export_nn_dataset.arch_id compute it; whitespace-free md5 of the
code if no graph can be built), and every NN Dataset network with the same id.
Scopes: CIFAR-10 networks (as the MinHash check) and all networks in the installed DB.
Read-only on the DB, CPU only, no training, no accuracies read.

Positive control: the record file must match GenFractalNet-be935b7b in the dataset.

Usage (venv active, from ~/nn-gpt):
  nice -n 19 python ~/e17/archuid/e17_archuid.py OUT.json FILE.py [FILE.py ...]
"""
import hashlib
import json
import re
import sys
import time
import warnings
from pathlib import Path

import ab.nn.api as api
from ab.nn.util import ArchUID as mod

OUT = Path(sys.argv[1]).expanduser()
FILES = [Path(p).expanduser() for p in sys.argv[2:]]
if OUT.exists():
    sys.exit(f"{OUT} exists; refusing to overwrite")


def code_md5(src):
    return hashlib.md5(re.sub(r"\s", "", src).encode()).hexdigest()


def arch_id(src):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if mod.is_model_code(src):
                g = mod.source_graph(src)
                if len(g.keys):
                    return mod.wl_hash(g), "wl"
        except Exception:  # noqa: BLE001
            pass
    return code_md5(src), "md5"


t0 = time.time()
ours = {}
for f in FILES:
    src = f.read_text(encoding="utf-8")
    uid, how = arch_id(src)
    ours[f.name] = {"file": str(f), "file_md5": hashlib.md5(src.encode()).hexdigest(),
                    "arch_uid": uid, "method": how}
    print(f"{f.name}: {how} {uid}", flush=True)

scopes = {
    "cifar10": api.data(task="img-classification", dataset="cifar-10", metric="acc", unique_nn=True),
    "all": api.data(unique_nn=True),
}
cache = {}  # code md5 -> (arch_uid, method)
res = {"archuid_module": {"path": mod.__file__,
                          "sha256": hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()},
       "models": ours, "scopes": {}}
for name, df in scopes.items():
    df = df.drop_duplicates("nn")
    by_uid, n_md5 = {}, 0
    for i, r in enumerate(df.itertuples()):
        src = str(r.nn_code)
        k = code_md5(src)
        if k not in cache:
            cache[k] = arch_id(src)
        uid, how = cache[k]
        n_md5 += how == "md5"
        by_uid.setdefault(uid, []).append(r.nn)
        if i % 2000 == 0:
            print(f"{name}: {i}/{len(df)}  {time.time() - t0:.0f}s", flush=True)
    res["scopes"][name] = {
        "networks": len(df), "distinct_arch_uids": len(by_uid), "md5_fallbacks": n_md5,
        "matches": {m: by_uid.get(v["arch_uid"], []) for m, v in ours.items()},
    }
    print(f"{name}: {len(df)} networks, {len(by_uid)} distinct ids", flush=True)
    for m in ours:
        print(f"  {m}: {res['scopes'][name]['matches'][m] or 'no match'}", flush=True)
    res["seconds"] = round(time.time() - t0)
    OUT.write_text(json.dumps(res, indent=1))  # after each scope, so a failure in "all" keeps cifar10
print(f"-> {OUT}")
