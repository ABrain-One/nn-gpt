"""E22 generation: the cluster LLM, as a researcher, redesigns how the record's two pretrained backbones are combined.

Usage (on .58, ~/nn-gpt venv, PYTHONPATH=~/nn-gpt): python e22_gen.py ARM ROUND BAR_DIR OUT_DIR SEED [--history H.json]
ARM web | noweb; BAR_DIR holds the record (new_nn.py md5 37e8bbd4, dataframe.df, prm_override.json).
Both arms: the same researcher prompt (Dr. Ignatov, 24 Nov: name the model being improved, ask for the newest
techniques, substantial changes, at least one essentially better design per 10-20; failures are acceptable), the same
fixed parts, seeds SEED + k, temperature 0.7, top-p 0.95, thinking off, one request at a time, 20 proposals.
web, per proposal: (1) the LLM writes two web search queries for the technique it wants to use; (2) sch (localhost:8007,
API mode, 4 results per query) returns pages; pages with at least 500 characters are shown (at most 6, 6,000 characters
each) as P1..Pn; (3) the LLM writes the model and an <evidence> list [{"change", "page", "quote"}]: every change must
quote its page exactly; a quote counts if, whitespace-normalised and case-insensitive, it is a substring of that page
(at least 20 characters). At least one verified quote is required and every listed quote must verify.
noweb: step (3) without pages and without evidence.
Checks on the code (both arms), with up to 3 attempts per proposal (the error goes back to the LLM):
  - the TorchVision class, supported_hyperparameters, train_setup and learn are character-identical to the record;
  - Net builds exactly two backbones with TorchVision("efficientnet_b3", ...) and TorchVision("efficientnet_b1", ...);
    no other pretrained source (timm, torch.hub, load_state_dict_from_url, from_pretrained, torchvision.models outside
    the TorchVision class), no file, network or process access;
  - e22_smoke.py passes (train_setup + learn on 2 random batches of 4 at 256 x 256, eval forward, output (4, 10));
  - at most 30,207,483 parameters (1.5 x the record's 20,138,322);
  - not the record's or an earlier design's architecture (ArchUID of ab.nn.util.ArchUID).
Writes OUT_DIR/prompt.txt and per proposal OUT_DIR/synth_nn/B<k>/: new_nn.py, prm_override.json and dataframe.df (the
record's), queries.json and pages.jsonl (web), evidence.json (web, verified quotes), full_output.txt, attempts.json.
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
LLM = os.environ.get("E22_LLM", "http://132.187.14.67:30005/v1/chat/completions")
SCH = os.environ.get("E22_SCH", "http://localhost:8007/sch")
MODEL, SAMPLES, TRIES, CAP = "qwen38-27b", int(os.environ.get("E22_SAMPLES", "20")), 3, 30_207_483
HERE = Path(__file__).resolve().parent
REC = (BAR / "new_nn.py").read_text()
HIST = json.loads(HISTF.read_text()) if HISTF else []
PRM = json.loads((BAR / "prm_override.json").read_text())


def segments(src):
    """Source of the protected parts: class TorchVision and the Net methods supported_hyperparameters (module level),
    train_setup, learn."""
    tree = ast.parse(src)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "TorchVision":
            out["class TorchVision"] = ast.get_source_segment(src, node)
        if isinstance(node, ast.FunctionDef) and node.name == "supported_hyperparameters":
            out["supported_hyperparameters"] = ast.get_source_segment(src, node)
        if isinstance(node, ast.ClassDef) and node.name == "Net":
            for f in node.body:
                if isinstance(f, ast.FunctionDef) and f.name in ("train_setup", "learn"):
                    out[f"Net.{f.name}"] = ast.get_source_segment(src, f)
    return out


PROTECTED = segments(REC)
assert set(PROTECTED) == {"class TorchVision", "supported_hyperparameters", "Net.train_setup", "Net.learn"}
FORBIDDEN = re.compile(r"\btimm\b|torch\.hub|load_state_dict_from_url|from_pretrained|\bopen\(|requests|urllib|"
                       r"subprocess|os\.system|socket|torch\.load\(")


def arch_uid(src):
    try:
        from ab.nn.util.ArchUID import is_model_code, source_graph, wl_hash
        if is_model_code(src):
            g = source_graph(src)
            if len(g.keys):
                return wl_hash(g)
    except Exception:  # noqa: BLE001
        pass
    return None


SEEN = {u for u in [arch_uid(REC)] + [h.get("arch_uid") for h in HIST] if u}


def check_code(src):
    try:
        seg = segments(src)
    except SyntaxError as e:
        return f"the file does not parse: {e}"
    for k, v in PROTECTED.items():
        if seg.get(k) != v:
            return f"{k} must stay exactly as in the record (character for character)"
    tv_class = seg["class TorchVision"]
    rest = src.replace(tv_class, "")
    calls = re.findall(r"TorchVision\(\s*['\"]([A-Za-z0-9_]+)['\"]", rest)
    if sorted(calls) != ["efficientnet_b1", "efficientnet_b3"]:
        return (f"Net must build exactly two backbones, TorchVision(\"efficientnet_b3\", ...) and "
                f"TorchVision(\"efficientnet_b1\", ...); found {calls}")
    if re.search(r"torchvision\.models", rest) or FORBIDDEN.search(rest):
        return "no other pretrained weights or models, and no file, network or process access"
    return ""


def smoke(src, d):
    f = d / "new_nn.py"
    f.write_text(src)
    try:
        p = subprocess.run([sys.executable, str(HERE / "e22_smoke.py"), str(f)], capture_output=True, text=True,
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
CIFAR-10 model with pretrained backbones in the NN Dataset (rl-bb-init-9afa16ef), 96.75% test accuracy after exactly \
one training epoch (mean of 10 trainings). It combines two ImageNet-pretrained torchvision backbones, EfficientNet-B3 \
and EfficientNet-B1, in a very simple way: B3's output is globally pooled, B1's pooled output is resized to 14x14 and \
passed through two small fractal conv units, and the two vectors are concatenated and classified by one linear layer.
Redesign HOW the outputs of the two backbones are taken and combined, using the newest and most effective techniques \
(for example self-attention or cross-attention over the backbones' feature maps, gated or learned fusion, multi-scale \
features from intermediate stages, better pooling or normalisation of the fused features, or other ideas from recent \
research). Make a substantial, well-founded change, not a small cosmetic edit. Many designs may fail and that is \
acceptable: what matters is that at least one in 10 to 20 of your designs is clearly better, judged only by the test \
accuracy after exactly one epoch with the fixed training.
FIXED (checked automatically): the class TorchVision, supported_hyperparameters, train_setup and learn stay exactly as \
in the given code, character for character; Net builds exactly the two backbones TorchVision("efficientnet_b3", ...) \
and TorchVision("efficientnet_b1", ...) with their pretrained weights (you may change the wrapper's arguments, e.g. \
truncate=2 keeps the spatial feature map instead of the pooled vector, and how you use their outputs); no other \
pretrained weights. Training is fixed: SGD lr 0.01, momentum 0.9, batch 32, images 256x256, one epoch, no AMP; the \
whole network is trained, so new trainable parts must learn within one epoch. At most 30,207,483 parameters in total \
(the record has 20,138,322). Keep the constructor Net(in_shape, out_shape, prm, device) and forward(x). Use only PyTorch \
and torchvision.
Return the complete file in one <nn></nn> block, then a short <reason></reason>: which technique you used and why it \
should raise the one-epoch accuracy."""
if ARM == "web":
    SYSTEM += ("\nYou have searched the web for this. Base every change on the web pages you are given and prove it: "
               "after </nn>, return <evidence>[{\"change\": \"...\", \"page\": \"P2\", \"quote\": \"...\"}]</evidence> "
               "with, for every change, a quote copied EXACTLY, character for character, from that page (20 to 300 "
               "characters). Quotes are checked against the pages; a design without a verified quote is rejected.")
USER = "THE MODEL TO IMPROVE (the record):\n<nn>\n" + REC.strip() + "\n</nn>\n"
if HIST:
    tried = [h for h in HIST if h.get("acc") is not None]
    USER += "\nYOUR DESIGNS SO FAR (one-epoch test accuracy of one training; the record had " \
            f"{HIST[0].get('record_acc', 96.75):.2f}% in the same screening):\n" + "\n".join(
                f"- {h['idea'][:200]}: {h['acc']:.2f}%" for h in tried) + "\n"
    if tried:
        best = max(tried, key=lambda h: h["acc"])
        USER += f"\nYOUR BEST DESIGN SO FAR ({best['acc']:.2f}%):\n<nn>\n{best['code'].strip()}\n</nn>\n"
QUERY_ASK = ("Before you design, decide which technique you want to use and write two web search queries that will find "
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
        if not err and res.get("params", 0) > CAP:
            err = f"the model has {res['params']:,} parameters; the limit is {CAP:,}"
        if not err:
            u = arch_uid(code)
            if u and u in SEEN:
                err = "this architecture is the record's or one of your earlier designs; make a real change"
            res["arch_uid"] = u
        attempts.append({"stage": "smoke", "try": t, "ok": not err, "error": err or None,
                         **{k2: v for k2, v in res.items() if k2 in ("params", "trainable", "seconds", "cpu_fallback",
                                                                     "arch_uid")}})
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
    SEEN.add(attempts[-1].get("arch_uid"))
    (d / "new_nn.py").write_text(code)
    (d / "prm_override.json").write_text(json.dumps(PRM))
    (d / "prm_source.txt").write_text(f"E22 {ARM} r{RND}: record settings\n")
    shutil.copy2(BAR / "dataframe.df", d / "dataframe.df")
    if ARM == "web":
        (d / "evidence.json").write_text(json.dumps(evidence, indent=1))
    n_ok += 1
    print(f"{ARM} r{RND} B{k}: ok ({attempts[-1].get('params', 0):,} params"
          + (f", {len(evidence)} verified quotes" if ARM == "web" else "") + ")", flush=True)
print(f"[e22] done {ARM} round {RND}: {n_ok}/{SAMPLES} valid")
