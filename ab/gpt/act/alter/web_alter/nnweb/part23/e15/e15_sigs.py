"""MinHash signatures of every CIFAR-10 network with code in the installed NN Dataset (read-only on the DB, CPU).

Usage (venv active, from ~/nn-gpt): nice -n 19 python ~/e15/e15_sigs.py ~/e15/dataset_sigs.npz
Uses ab.nn.api.data(task img-classification, dataset cifar-10, metric acc, unique_nn=True): one row per network.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab.nn.api as api  # noqa: E402
import e15_mh as mh  # noqa: E402

OUT = Path(sys.argv[1]).expanduser()
df = api.data(task="img-classification", dataset="cifar-10", metric="acc", unique_nn=True)
df = df.drop_duplicates("nn")
names, sigs = [], []
for i, r in enumerate(df.itertuples()):
    names.append(r.nn)
    sigs.append(mh.signature(str(r.nn_code)))
    if i % 2000 == 0:
        print(f"{i}/{len(df)}", flush=True)
np.savez_compressed(OUT, names=np.array(names), sigs=np.stack(sigs))
print(f"{len(names)} networks -> {OUT}")
