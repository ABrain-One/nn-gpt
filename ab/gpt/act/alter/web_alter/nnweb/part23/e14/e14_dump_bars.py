"""Write the code of the two bar models from the installed NN Dataset to ~/E13_export/bar_models/ (read-only on the DB).

Usage (on .57, venv active, from ~/nn-gpt): python ~/e13/e14_dump_bars.py
"""
from pathlib import Path

import ab.nn.api as api

OUT = Path("~/E13_export/bar_models").expanduser()
OUT.mkdir(parents=True, exist_ok=True)
for nn in ("rl-bb-init-9afa16ef0a594d169de27b3937e62168", "GenFractalNet-be935b7beafbbdbd6338c39b635ef3f3"):
    df = api.data(only_best_accuracy=True, task="img-classification", dataset="cifar-10", metric="acc", nn=nn)
    r = df.sort_values("accuracy", ascending=False).iloc[0]
    (OUT / f"{nn}.py").write_text(str(r.nn_code))
    print(f"{nn}: {len(str(r.nn_code).splitlines())} lines -> {OUT / (nn + '.py')}")
