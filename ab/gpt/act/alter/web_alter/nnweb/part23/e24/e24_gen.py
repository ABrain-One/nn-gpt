"""E24 generation: the cluster LLM, as a researcher, redesigns the FINE-TUNING RECIPE of the pretrained record; the
architecture stays fixed (no training here).

Usage (on .58, ~/nn-gpt venv, PYTHONPATH=~/nn-gpt): python e24_gen.py ARM ROUND BAR_DIR OUT_DIR SEED [--history H.json]
ARM web | noweb. As E22 (e22_gen.py 0dd465ec: same LLM settings, seeds, live search with verified quotes for web, the
same evidence rule, up to 3 attempts), except for what may change and what is checked:
  - every top-level part of the record (record_97.py, md5 37e8bbd4) stays character-identical, and inside class Net
    every method except train_setup and learn; new top-level helpers (functions, classes) may be added;
  - the file defines TOTAL_EPOCHS = 2 at module level (the number of epochs of the run; it is set to 10 for the
    verification); learn is called once per epoch with the whole training set;
  - train_setup or learn use prm['lr'] and prm['momentum'] (LEMUR's declared hyperparameters stay in use);
  - the smoke test (e24_smoke.py: train_setup, two learn calls on 4 random batches of 8 at 256 x 256, eval forward)
    passes, the parameter count equals the record's (20,138,322), and the second learn call takes at most 2x the
    record's time in the same smoke test (measured once at start);
  - no other weights, no file, network or process access; duplicates (an identical train_setup + learn source) are
    rejected; the ArchUID check of E22 is not used, the architecture being the record's by construction.
"""
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ARM, RND = sys.argv[1], int(sys.argv[2])
BAR, OUT, SEED = Path(sys.argv[3]).expanduser(), Path(sys.argv[4]).expanduser(), int(sys.argv[5])
HISTF = Path(sys.argv[sys.argv.index("--history") + 1]).expanduser() if "--history" in sys.argv else None
if ARM not in ("web", "noweb"):
    sys.exit("ARM is web or noweb")
if OUT.exists():
    sys.exit(f"{OUT} exists")
LLM = os.environ.get("E24_LLM", "http://132.187.14.67:30005/v1/chat/completions")
SCH = os.environ.get("E24_SCH", "http://localhost:8007/sch")
MODEL, SAMPLES, TRIES = "qwen38-27b", int(os.environ.get("E24_SAMPLES", "20")), 3
REC_PARAMS = 20_138_322
HERE = Path(__file__).resolve().parent
REC = (BAR / "new_nn.py").read_text()
HIST = json.loads(HISTF.read_text()) if HISTF else []
PRM = json.loads((BAR / "prm_override.json").read_text())


def parts(src):
    """Top-level nodes (by name, source) and the Net methods (by name, source)."""
    tree = ast.parse(src)
    top, net = {}, {}
    for node in tree.body:
        name = getattr(node, "name", None) or ast.get_source_segment(src, node)[:80]
        top[name] = ast.get_source_segment(src, node)
        if isinstance(node, ast.ClassDef) and node.name == "Net":
            for f in node.body:
                if isinstance(f, ast.FunctionDef):
                    net[f.name] = ast.get_source_segment(src, f)
    return top, net


REC_TOP, REC_NET = parts(REC)
assert "train_setup" in REC_NET and "learn" in REC_NET
FORBIDDEN = re.compile(r"\btimm\b|torch\.hub|load_state_dict_from_url|from_pretrained|\bopen\(|requests|urllib|"
                       r"subprocess|os\.system|socket|torch\.load\(|torch\.save\(")


def recipe(src):
    _, net = parts(src)
    return (net.get("train_setup") or "") + "\n" + (net.get("learn") or "")


SEEN = {recipe(REC)} | {recipe(h["code"]) for h in HIST if h.get("code")}


def check_code(src):
    try:
        top, net = parts(src)
    except SyntaxError as e:
        return f"the file does not parse: {e}"
    for name, seg in REC_TOP.items():
        if name == "Net":
            continue
        if top.get(name) != seg:
            return f"{name} must stay exactly as in the record (character for character); only add new helpers"
    for name, seg in REC_NET.items():
        if name in ("train_setup", "learn"):
            continue
        if net.get(name) != seg:
            return f"Net.{name} must stay exactly as in the record; change only train_setup and learn"
    if len(re.findall(r"^TOTAL_EPOCHS\s*=\s*2\s*$", src, re.M)) != 1:
        return "define TOTAL_EPOCHS = 2 exactly once at module level (the run's number of epochs)"
    r = recipe(src)
    if "prm['lr']" not in r and 'prm["lr"]' not in r or ("prm['momentum']" not in r and 'prm["momentum"]' not in r):
        return "train_setup or learn must use prm['lr'] and prm['momentum'] (e.g. as base values you scale)"
    if FORBIDDEN.search(src):
        return "no other pretrained weights, and no file, network or process access"
    if r in SEEN:
        return "this recipe is the record's or one of your earlier designs; make a real change"
    return ""


def smoke(src, d):
    f = d / "new_nn.py"
    f.write_text(src)
    try:
        p = subprocess.run([sys.executable, str(HERE / "e24_smoke.py"), str(f)], capture_output=True, text=True,
                           timeout=900)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "the smoke test took longer than 900 s"}
    line = [x for x in p.stdout.splitlines() if x.startswith("SMOKE ")]
    return json.loads(line[-1][6:]) if line else {"ok": False, "error": (p.stderr or "no output")[-800:]}


def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat(messages, seed, max_tokens):
    body = {"model": MODEL, "temperature": 0.7, "top_p": 0.95, "max_tokens": max_tokens, "seed": seed,
            "chat_template_kwargs": {"enable_thinking": False}, "messages": messages}
    err = None
    for _ in range(3):
        try:
            txt = post(LLM, body, 900)["choices"][0]["message"]["content"]
            return re.sub(r"<think>.*?</think>", "", txt, flags=re.S)
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(30)
    raise RuntimeError(f"LLM failed: {err}")


def norm(s):
    return re.sub(r"\s+", " ", s or "").strip().lower()


SYSTEM = f"""You are a deep-learning researcher. Your task is to improve a state-of-the-art image classifier: the best \
CIFAR-10 model with pretrained backbones in the NN Dataset (rl-bb-init-9afa16ef), 96.75% test accuracy after one \
epoch (mean of 10 trainings). Its architecture (ImageNet-pretrained EfficientNet-B3 and EfficientNet-B1 with a small \
fusion head) stays FIXED. Its fine-tuning recipe is very simple: plain SGD with a constant learning rate 0.01 and \
momentum 0.9 for every parameter, gradient clipping at norm 3.0 and mixed precision; no schedule, no warm-up, no \
regularisation of the loss.
Redesign the FINE-TUNING RECIPE (train_setup and learn) to reach the highest test accuracy for a fixed budget of \
TOTAL_EPOCHS epochs, using the newest and most effective fine-tuning techniques (for example learning-rate schedules \
with warm-up, layer-wise or discriminative learning rates for the pretrained backbones and the new head, other \
optimisers, label smoothing, weight averaging such as EMA, freezing or partial freezing, \
batch-level augmentation such as mixup or cutmix, or other ideas from recent research). Make a substantial, \
well-founded change, not a small cosmetic edit. Many designs may fail and that is acceptable: what matters is that at \
least one in 10 to 20 of your designs is clearly better. Screening uses TOTAL_EPOCHS = 2; the best recipes are then \
run with TOTAL_EPOCHS = 10 and judged by the test accuracy after the last epoch, so the recipe must work for any \
TOTAL_EPOCHS (the model is evaluated in eval mode after every learn call).
FIXED (checked automatically): every part of the file except train_setup and learn stays exactly as given, character \
for character (you may add new helper functions or classes at module level); define TOTAL_EPOCHS = 2 once at module \
level; learn(train_data) is called once per epoch with the whole training set (batch 32, images 256x256, random \
flips; you cannot change the batch size or the data pipeline) and keeps its own epoch counter; use prm['lr'] (0.01) and \
prm['momentum'] (0.9) as base values; the cost of one epoch may be at most 2x the record's; no other pretrained weights.
Return the complete file in one <nn></nn> block, then a short <reason></reason>: which techniques you used and why they \
should raise the accuracy."""
if ARM == "web":
    SYSTEM += ("\nYou have searched the web for this. Base every change on the web pages you are given and prove it: "
               "after </nn>, return <evidence>[{\"change\": \"...\", \"page\": \"P2\", \"quote\": \"...\"}]</evidence> "
               "with, for every change, a quote copied EXACTLY, character for character, from that page (20 to 300 "
               "characters). Quotes are checked against the pages; a design without a verified quote is rejected.")
USER = "THE MODEL WHOSE RECIPE YOU IMPROVE (the record):\n<nn>\n" + REC.strip() + "\n</nn>\n"
if HIST:
    tried = [h for h in HIST if h.get("acc") is not None]
    USER += "\nYOUR RECIPES SO FAR (test accuracy after 2 epochs of one training; the record had " \
            f"{HIST[0].get('record_acc', 96.75):.2f}% after 2 epochs in the same screening):\n" + "\n".join(
                f"- {h['idea'][:200]}: {h['acc']:.2f}%" for h in tried) + "\n"
    if tried:
        best = max(tried, key=lambda h: h["acc"])
        USER += f"\nYOUR BEST DESIGN SO FAR ({best['acc']:.2f}%):\n<nn>\n{best['code'].strip()}\n</nn>\n"
QUERY_ASK = ("Before you design, decide which fine-tuning technique you want to use and write two web search queries that "
             "will find "
             "pages describing it (papers, documentation, tutorials, code). Answer only with JSON: "
             "{\"technique\": \"...\", \"queries\": [\"...\", \"...\"]}")


def search(queries):
    pages, seen = [], set()
    for q in queries[:2]:
        try:
            items = post(SCH, {"q": q, "n": 4, "with_html": False, "lang": "en"}, 300).get("items", [])
        except Exception:  # noqa: BLE001
            items = []
        for it in items:
            u, t = it.get("url"), it.get("text") or ""
            if u and u not in seen and len(t) >= 500:
                seen.add(u)
                pages.append({"url": u, "query": q, "text": t[:6000]})
    return pages[:6]


def check_evidence(txt, pages):
    m = re.findall(r"<evidence>(.*?)</evidence>", txt, re.S)
    try:
        ev = json.loads(m[-1]) if m else None
    except ValueError:
        ev = None
    if not isinstance(ev, list) or not ev:
        return None, "missing <evidence> list with at least one quote"
    ok = []
    for e in ev:
        if not isinstance(e, dict):
            return None, "every evidence item must be an object with change, page and quote"
        pid, q = str(e.get("page", "")), str(e.get("quote", ""))
        i = int(pid[1:]) - 1 if re.fullmatch(r"P\d+", pid) else -1
        if not 0 <= i < len(pages):
            return None, f"evidence page {pid} does not exist"
        if len(norm(q)) < 20 or norm(q) not in norm(pages[i]["text"]):
            return None, f"the quote for \"{str(e.get('change'))[:60]}\" is not on page {pid} exactly; copy it exactly"
        ok.append({"change": str(e.get("change", ""))[:300], "page": pid, "url": pages[i]["url"], "quote": q[:300]})
    return ok, ""


OUT.mkdir(parents=True)
_r = smoke(REC.replace("import gc\n", "import gc\nTOTAL_EPOCHS = 2\n", 1), OUT)
(OUT / "record_smoke.json").write_text(json.dumps(_r))
if not _r.get("ok"):
    sys.exit(f"the record fails the smoke test: {_r.get('error')}")
REC_LEARN = None if _r.get("cpu_fallback") else _r.get("learn_seconds")
print(f"[e24] record smoke: learn {REC_LEARN} s" + (" (CPU fallback: no cost limit)" if REC_LEARN is None else ""),
      flush=True)
(OUT / "new_nn.py").unlink(missing_ok=True)
(OUT / "prompt.txt").write_text(SYSTEM + "\n\n=== USER ===\n" + USER)
n_ok = 0
for k in range(SAMPLES):
    d = OUT / "synth_nn" / f"B{k}"
    d.mkdir(parents=True)
    seed = SEED + k
    log, attempts, pages = [], [], []
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]
    if ARM == "web":
        for t in range(2):
            qt = chat(msgs + [{"role": "user", "content": QUERY_ASK}], seed + 500 * t, 512)
            log.append("QUERIES:\n" + qt)
            try:
                qj = json.loads(re.findall(r"\{.*\}", qt, re.S)[-1])
                queries = [str(q) for q in qj.get("queries", [])][:2]
            except (ValueError, IndexError):
                queries = []
            pages = search(queries) if queries else []
            attempts.append({"stage": "search", "try": t, "queries": queries, "pages": len(pages)})
            if pages:
                break
        (d / "queries.json").write_text(json.dumps(attempts, indent=1))
        (d / "pages.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pages))
        if not pages:
            (d / "full_output.txt").write_text("\n\n=====\n\n".join(log))
            (d / "attempts.json").write_text(json.dumps(attempts + [{"stage": "smoke", "ok": False,
                                                                     "error": "no usable web page"}], indent=1))
            print(f"web r{RND} B{k}: no usable web page", flush=True)
            continue
        msgs[1]["content"] = USER + "\nWEB PAGES YOU FOUND:\n" + "\n\n".join(
            f"[P{i + 1}] {p['url']}\n{p['text']}" for i, p in enumerate(pages))
    msgs[1]["content"] += "\nWrite your design now. Begin with <nn>."
    ok, evidence = False, []
    for t in range(TRIES):
        txt = chat(msgs, seed + 1000 * (t + 1), 8192)
        log.append(txt)
        code = (re.findall(r"<nn>(.*?)</nn>", txt, re.S) or [""])[-1].strip()
        err = "" if code else "no <nn> block"
        if not err and ARM == "web":
            evidence, err = check_evidence(txt, pages)
        if not err:
            err = check_code(code)
        res = {}
        if not err:
            res = smoke(code, d)
            err = "" if res.get("ok") else f"the smoke test failed: {res.get('error')}"
        if not err and res.get("params") != REC_PARAMS:
            err = f"the model has {res.get('params'):,} parameters, the record {REC_PARAMS:,}: the architecture must not change"
        if not err and res.get("learn_seconds") and REC_LEARN and res["learn_seconds"] > 2 * REC_LEARN:
            err = (f"one epoch of your recipe costs {res['learn_seconds'] / REC_LEARN:.1f}x the record's; the limit is "
                   f"2x")
        attempts.append({"stage": "smoke", "try": t, "ok": not err, "error": err or None,
                         **{k2: v for k2, v in res.items() if k2 in ("params", "trainable", "seconds", "cpu_fallback",
                                                                     "learn_seconds")}})
        if not err:
            ok = True
            break
        msgs += [{"role": "assistant", "content": txt},
                 {"role": "user", "content": f"Not accepted: {err}\nFix it and return the complete file again "
                                             f"(and the evidence, if required). Begin with <nn>."}]
    (d / "full_output.txt").write_text("\n\n=====\n\n".join(log))
    (d / "attempts.json").write_text(json.dumps(attempts, indent=1))
    if not ok:
        (d / "new_nn.py").unlink(missing_ok=True)
        print(f"{ARM} r{RND} B{k}: rejected ({attempts[-1].get('error', '')[:90]})", flush=True)
        continue
    SEEN.add(recipe(code))
    (d / "new_nn.py").write_text(code)
    (d / "prm_override.json").write_text(json.dumps(PRM))
    (d / "prm_source.txt").write_text(f"E24 {ARM} r{RND}: record settings, LLM recipe\n")
    shutil.copy2(BAR / "dataframe.df", d / "dataframe.df")
    if ARM == "web":
        (d / "evidence.json").write_text(json.dumps(evidence, indent=1))
    n_ok += 1
    print(f"{ARM} r{RND} B{k}: ok ({attempts[-1].get('params', 0):,} params"
          + (f", {len(evidence)} verified quotes" if ARM == "web" else "") + ")", flush=True)
print(f"[e24] done {ARM} round {RND}: {n_ok}/{SAMPLES} valid")
