"""E21 generation: the cluster LLM chooses configurations of the pretrained record (no training).

Usage (on .58): python3 e21_gen.py ARM ROUND CATALOG.json BAR_DIR OUT_DIR SEED [--evidence EVIDENCE.json]
                [--history HISTORY.json]
ARM web | noweb. Both arms get the same task text, the same table of allowed backbones (name, parameters, relative cost
per training step; no accuracies) and the same rules; web additionally gets the frozen, quote-verified evidence
(e21_web.py) and must cite at least one fact id. From round 2, HISTORY.json lists this arm's own earlier configurations
with their screening results (epoch 1, epoch 2, predicted best within 50 epochs). 10 proposals, seeds SEED + k,
temperature 0.7, top-p 0.95, thinking off, one request at a time, up to 2 repairs with the error.
A proposal is valid if: both backbones are allowed for their role (catalog: built, role works, measured), the estimated
pair cost (step_ms A + step_ms B) is at most 3x the record's step and the summed peak memory at most 18,000
MiB (Amendment 2), optimizer sgd (lr 0.001-0.05, weight_decay 0) or
adamw (lr 0.00001-0.001, weight_decay 0-0.1), it is not the record's configuration and not a configuration this arm
proposed before (same backbones, optimizer, lr and weight decay), and (web) it cites at least one existing fact id.
Writes OUT_DIR/synth_nn/B<k>/ with cfg.json, new_nn.py (e21_render.py from BAR_DIR/new_nn.py = the record),
prm_override.json (lr from the config; batch 32, momentum 0.9, dropout 0.2, norm_256_flip as the record),
dataframe.df, full_output.txt and attempts.json, and OUT_DIR/prompt.txt (the system prompt); B<k> without new_nn.py if no valid proposal after the repairs.
"""
import json
import os
import random
import re
import shutil
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e21_render as R  # noqa: E402

ARM, RND, CATF, BAR, OUT, SEED = sys.argv[1], int(sys.argv[2]), *(Path(a).expanduser() for a in sys.argv[3:6]), \
    int(sys.argv[6])


def opt(name):
    return Path(sys.argv[sys.argv.index(name) + 1]).expanduser() if name in sys.argv else None


EVF, HISTF = opt("--evidence"), opt("--history")
if ARM not in ("web", "noweb") or (ARM == "web") != bool(EVF):
    sys.exit("ARM web needs --evidence; noweb must not get it")
if OUT.exists():
    sys.exit(f"{OUT} exists")
LLM = os.environ.get("E21_LLM", "http://132.187.14.67:30005/v1/chat/completions")
MODEL, SAMPLES, MAX_COST, MAX_MIB = "qwen38-27b", 10, 3.0, 18000  # Amendment 2: memory limit (A + B peak, MiB)
CAT = json.loads(CATF.read_text())
REC_MS = CAT["_meta"]["record_step_ms"]
OK = {n: r for n, r in CAT.items() if not n.startswith("_") and "step_ms" in r}
OK_A = {n for n, r in OK.items() if r.get("ok_a")}
OK_B = {n for n, r in OK.items() if r.get("ok_b")}
SRC = R.template(BAR / "new_nn.py")
EVID = json.loads(EVF.read_text()) if EVF else []
EV_IDS = {f["id"] for f in EVID}
HIST = json.loads(HISTF.read_text()) if HISTF else []
RECORD_CFG = ("efficientnet_b3", "efficientnet_b1", "sgd", 0.01, 0.0)
PRM = {"batch": 32, "momentum": 0.9, "dropout": 0.2, "transform": "norm_256_flip"}


def key(c):
    return (c["backbone_a"], c["backbone_b"], c["optimizer"], round(float(c["lr"]), 7), round(float(c["weight_decay"]), 6))


seen = {RECORD_CFG} | {key(h["cfg"]) for h in HIST}
table = "\n".join(f"- {n}: {OK[n]['params'] / 1e6:.1f}M parameters, cost {OK[n]['step_ms'] / REC_MS:.2f} x record step, "
                  f"memory {OK[n]['peak_mib'] / 1024:.1f} GB, roles {'A' if n in OK_A else ''}{'B' if n in OK_B else ''}"
                  for n in sorted(OK))
SYSTEM = f"""You configure a CIFAR-10 image classifier (10 classes; images resized to 256x256) built from two \
ImageNet-pretrained torchvision backbones joined by a FIXED simple head: backbone A is globally average-pooled; backbone \
B feeds two small trainable fractal conv units, then pooling; the two feature vectors are concatenated and one linear \
layer classifies. The whole network is fine-tuned with batch 32 and momentum 0.9 (SGD momentum or AdamW beta1).
Goal: the highest test accuracy after extended training (50 epochs). Proposals are first screened by a 2-epoch \
training and an accuracy predictor; the best are trained for 50 epochs.
The current best configuration (the record): A efficientnet_b3, B efficientnet_b1, SGD, lr 0.01, no weight decay: \
96.75% test accuracy after 1 epoch (mean of 10 trainings).
You choose: backbone_a and backbone_b from the allowed list (each allowed for its role), optimizer "sgd" (lr 0.001 to \
0.05, weight_decay 0) or "adamw" (lr 0.00001 to 0.001, weight_decay 0 to 0.1), lr and weight_decay. The estimated \
cost of A plus B must be at most {MAX_COST:.0f} x the record's training step, and their memory together at most \
{MAX_MIB / 1024:.1f} GB (the GPU has 24 GB). Do not repeat the record or an earlier configuration.

ALLOWED BACKBONES (cost = measured training-step time relative to the record):
{table}
"""
if ARM == "web":
    SYSTEM += "\nVERIFIED WEB EVIDENCE (retrieved from the web; every quote was checked against its page):\n" + "\n".join(
        f"[{f['id']}] backbone {f['backbone'] or '-'} | {f['kind']} | {f['claim']} | quote: \"{f['quote']}\" | {f['url']}"
        for f in EVID) + ("\nBase your choice on this evidence and cite the ids of the facts you rely on in "
                          "\"evidence\" (at least one).\n")
if HIST:
    SYSTEM += "\nYOUR RESULTS SO FAR (2-epoch screening; predicted = predicted best accuracy within 50 epochs):\n" + "\n".join(
        f"- A {h['cfg']['backbone_a']}, B {h['cfg']['backbone_b']}, {h['cfg']['optimizer']} lr {h['cfg']['lr']} wd "
        f"{h['cfg']['weight_decay']}: " + (f"epoch 1 {h['e1']:.2f}%, epoch 2 {h['e2']:.2f}%, predicted {h['pred']:.2f}%"
                                           if h.get("e2") is not None else f"no result ({h.get('error', 'failed')})")
        for h in HIST) + "\n"
SYSTEM += ("\nAnswer with one JSON object inside <cfg></cfg> with the keys backbone_a, backbone_b, optimizer, lr, "
           "weight_decay, " + ("evidence (list of fact ids), " if ARM == "web" else "") + "reason (one or two sentences).")


def check(c):
    if not isinstance(c, dict):
        return "not a JSON object"
    try:
        a, b, o, lr, wd = c["backbone_a"], c["backbone_b"], c["optimizer"], float(c["lr"]), float(c["weight_decay"])
    except (KeyError, TypeError, ValueError) as e:
        return f"missing or invalid key: {e}"
    if a not in OK_A:
        return f"backbone_a {a} is not allowed for role A"
    if b not in OK_B:
        return f"backbone_b {b} is not allowed for role B"
    cost = (OK[a]["step_ms"] + OK[b]["step_ms"]) / REC_MS
    if cost > MAX_COST:
        return f"estimated cost {cost:.2f} x the record's step is above {MAX_COST:.0f}"
    mib = OK[a]["peak_mib"] + OK[b]["peak_mib"]
    if mib > MAX_MIB:
        return f"estimated memory {mib / 1024:.1f} GB is above {MAX_MIB / 1024:.1f} GB"
    if o == "sgd" and not (0.001 <= lr <= 0.05 and wd == 0):
        return "sgd needs lr in [0.001, 0.05] and weight_decay 0"
    if o == "adamw" and not (0.00001 <= lr <= 0.001 and 0 <= wd <= 0.1):
        return "adamw needs lr in [0.00001, 0.001] and weight_decay in [0, 0.1]"
    if o not in ("sgd", "adamw"):
        return f"optimizer {o} is not sgd or adamw"
    if key(c) in seen:
        return "this configuration was already proposed (or is the record); choose a different one"
    if ARM == "web":
        ev = c.get("evidence")
        if not (isinstance(ev, list) and ev and all(e in EV_IDS for e in ev)):
            return "cite at least one existing evidence id in \"evidence\""
    return ""


def call(messages, seed):
    body = {"model": MODEL, "temperature": 0.7, "top_p": 0.95, "max_tokens": 1024, "seed": seed,
            "chat_template_kwargs": {"enable_thinking": False}, "messages": messages}
    req = urllib.request.Request(LLM, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return re.sub(r"<think>.*?</think>", "", json.loads(r.read())["choices"][0]["message"]["content"], flags=re.S)
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(30)
    raise RuntimeError(f"LLM failed: {err}")


def parse(txt):
    m = re.findall(r"<cfg>(.*?)</cfg>", txt, re.S)
    s = m[-1] if m else (re.findall(r"\{.*\}", txt, re.S) or [""])[-1]
    try:
        return json.loads(s)
    except ValueError:
        return None


OUT.mkdir(parents=True)
(OUT / "prompt.txt").write_text(SYSTEM)  # the exact system prompt of this arm and round, for the provenance audit
n_ok = 0
for k in range(SAMPLES):
    d = OUT / "synth_nn" / f"B{k}"
    d.mkdir(parents=True)
    random.seed(SEED + k)
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Propose one configuration now (round {RND}, proposal {k + 1})."}]
    attempts, log, cfg = [], [], None
    for t in range(3):
        txt = call(msgs, SEED + k + 1000 * t)
        log.append(txt)
        c = parse(txt)
        err = check(c) if c is not None else "no JSON object in <cfg></cfg>"
        attempts.append({"stage": "check", "try": t, "ok": not err, "error": err or None, "cfg": c})
        if not err:
            cfg = c
            break
        msgs += [{"role": "assistant", "content": txt}, {"role": "user", "content": f"Not valid: {err}. Answer again."}]
    (d / "full_output.txt").write_text("\n\n=====\n\n".join(log))
    (d / "attempts.json").write_text(json.dumps(attempts, indent=1))
    if cfg is None:
        print(f"{ARM} r{RND} B{k}: no valid proposal ({attempts[-1]['error']})", flush=True)
        continue
    cfg = {"backbone_a": cfg["backbone_a"], "backbone_b": cfg["backbone_b"], "optimizer": cfg["optimizer"],
           "lr": float(cfg["lr"]), "weight_decay": float(cfg["weight_decay"]),
           "evidence": cfg.get("evidence", []) if ARM == "web" else [], "reason": str(cfg.get("reason", ""))[:600]}
    seen.add(key(cfg))
    (d / "cfg.json").write_text(json.dumps(cfg, indent=1))
    (d / "new_nn.py").write_text(R.render(SRC, cfg, OK[cfg["backbone_b"]]["channels_b"]))
    (d / "prm_override.json").write_text(json.dumps({"lr": cfg["lr"], **PRM}))
    (d / "prm_source.txt").write_text(f"E21 {ARM} r{RND}\n")
    shutil.copy2(BAR / "dataframe.df", d / "dataframe.df")
    n_ok += 1
    print(f"{ARM} r{RND} B{k}: {cfg['backbone_a']} + {cfg['backbone_b']}, {cfg['optimizer']} lr {cfg['lr']} wd "
          f"{cfg['weight_decay']}" + (f", evidence {cfg['evidence']}" if ARM == "web" else ""), flush=True)
print(f"[e21] done {ARM} round {RND}: {n_ok}/{SAMPLES} valid")
