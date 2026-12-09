"""Does a generated model still contain the original network, or was the network replaced by a new small one?
Per job: REPLACE = the plan says to replace the model/network as a whole with a simpler/new one (regex on the plan);
         KEPT    = share of the original's code lines still present in the generated code (difflib, line level).
Prints per arm: how often, and the accuracy of replaced vs kept models; then per network.
Usage: python whole_replace.py [RUNS_DIR] [ARM,ARM,...]
  python whole_replace.py ~/pilot5_runs base,self,web
  python whole_replace.py ~/web_alter_runs_exp3 staged_base_final,staged_web_final
"""
import difflib
import json
import re
import sys
from pathlib import Path

import pandas as pd

R = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "pilot5_runs"
ARMS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["base", "self", "web"]
REPL = re.compile(r"replac\w* (the )?(entire |whole |complete |existing )?([\w-]+ ){0,3}?(model|network|architecture|net|\w+model|\w+net)\b"
                  r"[^.]{0,80}?\bwith (a |an )?(much |very )?(simpler|smaller|small|new|custom|basic|simple|lightweight|shallow)", re.I)
rows = []
for a in ARMS:
    ev = pd.read_csv(R / a / "eval_results.csv").set_index("B")
    for line in open(R / a / "results.jsonl"):
        if not line.strip():
            continue
        r = json.loads(line)
        b = r["B"]
        s1 = R / a / "stage1" / f"B{b}.json"
        plan = (json.loads(s1.read_text()).get("plan") or {}) if s1.exists() else {}
        d = R / a / ("synth_nn" if r.get("code") else "failed") / f"B{b}"
        org = next(d.glob("original_*.py"), None)
        orig = org.read_text().splitlines() if org else []
        new = (d / "new_nn.py").read_text().splitlines() if (d / "new_nn.py").exists() else []
        kept = (sum(m.size for m in difflib.SequenceMatcher(None, orig, new, autojunk=False).get_matching_blocks())
                / max(1, len(orig))) if new and orig else None
        st = ev.loc[b, "status"] if b in ev.index else "?"
        rows.append(dict(arm=a, nn=r["nn"].split("-")[0], repl=bool(REPL.search(str(plan.get("change", "")))),
                         kept=kept, ok=st == "ok", acc=ev.loc[b, "acc"] if st == "ok" else None))
df = pd.DataFrame(rows)
df["low_kept"] = df.kept < 0.5
print(f"runs: {R} | arms: {', '.join(ARMS)} | REPLACE = plan replaces the whole network; low_kept = under 50% of the original lines kept")
for a, g in df.groupby("arm", sort=False):
    ok = g[g.ok]
    def m(x):
        return f"{x.acc.mean():.4f} (n={len(x)})" if len(x) else "-"
    print(f"  {a:18s} jobs {len(g):3d} | REPLACE plans {g.repl.sum():3d} ({g.repl.mean():.0%}) | low_kept {int(g.low_kept.sum()):3d} | "
          f"median kept {g.kept.median():.2f} | acc trained: REPLACE {m(ok[ok.repl])} vs other {m(ok[~ok.repl])}")
t = df.pivot_table(index="nn", columns="arm", values="repl", aggfunc="sum").reindex(columns=ARMS)
k = df.pivot_table(index="nn", columns="arm", values="kept", aggfunc="median").reindex(columns=ARMS).round(2)
print("\nREPLACE plans per network (count)                 | median share of original lines kept")
print(pd.concat([t, k], axis=1, keys=["replace", "kept"]).to_string())
