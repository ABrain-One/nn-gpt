"""E23 (Plan B) generation: from-scratch CIFAR-10 designs, each based on web pages the LLM retrieved itself and
justified by verified quotes, for the NN Dataset (no training here).

Usage (on .56, ~/nn-gpt venv, PYTHONPATH=~/nn-gpt): python e23_gen.py web ROUND BAR_DIR OUT_DIR SEED --sigs SIGS.npz
                [--history H.json]
BAR_DIR holds the model to improve (E19 step3, md5 2d3b5b81, 78.20% after one epoch) with its fixed settings.
Per proposal (seeds SEED + k, temperature 0.7, top-p 0.95, thinking off, one request at a time, and only while the
endpoint runs fewer than 2 requests in total, from its /metrics): (1) the LLM picks an architecture technique not in
its list of earlier ideas and writes two search queries; (2) sch (localhost:8007, 4 results per query) returns pages,
those of at least 500 characters shown (at most 6, 6,000 characters each); (3) the LLM writes the model and an
<evidence> list in which every change quotes its page exactly (verified as in E22).
Checks, up to 3 attempts: supported_hyperparameters, train_setup and learn character-identical to the base; no
pretrained weights or torchvision.models, no file, network or process access; e23_smoke.py passes (32x32 input);
at most 5,000,000 parameters; MinHash similarity at most 0.90 to each of the NN Dataset's 1-epoch CIFAR-10 networks
(SIGS, as E15-E19); ArchUID differs from the base and from every earlier design of E23.
Writes OUT_DIR/prompt.txt and per proposal OUT_DIR/synth_nn/B<k>/ (new_nn.py, prm_override.json, dataframe.df,
queries.json, pages.jsonl, evidence.json, full_output.txt, attempts.json).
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
if ARM != "web":
    sys.exit("E23 has only the web arm")
SIGS = Path(sys.argv[sys.argv.index("--sigs") + 1]).expanduser()
if OUT.exists():
    sys.exit(f"{OUT} exists")
LLM = os.environ.get("E23_LLM", "http://132.187.14.67:30005/v1/chat/completions")
SCH = os.environ.get("E23_SCH", "http://localhost:8007/sch")
MODEL, SAMPLES, TRIES, CAP = "qwen38-27b", int(os.environ.get("E23_SAMPLES", "20")), 3, 5_000_000
METRICS = os.environ.get("E23_METRICS", "http://132.187.14.67:30005/metrics")
HERE = Path(__file__).resolve().parent
REC = (BAR / "new_nn.py").read_text()
HIST = json.loads(HISTF.read_text()) if HISTF else []
PRM = json.loads((BAR / "prm_override.json").read_text())


def segments(src):
    """Source of the protected parts: supported_hyperparameters (module level) and the Net methods train_setup, learn."""
    tree = ast.parse(src)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "supported_hyperparameters":
            out["supported_hyperparameters"] = ast.get_source_segment(src, node)
        if isinstance(node, ast.ClassDef) and node.name == "Net":
            for f in node.body:
                if isinstance(f, ast.FunctionDef) and f.name in ("train_setup", "learn"):
                    out[f"Net.{f.name}"] = ast.get_source_segment(src, f)
    return out


PROTECTED = segments(REC)
assert set(PROTECTED) == {"supported_hyperparameters", "Net.train_setup", "Net.learn"}, PROTECTED.keys()
FORBIDDEN = re.compile(r"\btimm\b|torch\.hub|load_state_dict_from_url|from_pretrained|torchvision\.models|pretrained|"
                       r"\bweights\s*=|\bopen\(|requests|urllib|subprocess|os\.system|socket|torch\.load\(")
sys.path.insert(0, str(Path.home() / "e15"))
import e15_mh as mh  # noqa: E402
import numpy as np  # noqa: E402
_z = np.load(SIGS, allow_pickle=False)
DS_NAMES, DS_SIGS = list(_z["names"]), _z["sigs"]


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
            return f"{k} must stay exactly as in the given model (character for character)"
    if FORBIDDEN.search(src):
        return "no pretrained weights or torchvision models, and no file, network or process access"
    sims = mh.similarity(mh.signature(src), DS_SIGS)
    i = int(sims.argmax())
    if sims[i] > 0.90:
        return f"the design is too similar to an existing dataset model ({DS_NAMES[i]}, code similarity {sims[i]:.2f})"
    return ""


def smoke(src, d):
    f = d / "new_nn.py"
    f.write_text(src)
    try:
        p = subprocess.run([sys.executable, str(HERE / "e23_smoke.py"), str(f), json.dumps(PRM)], capture_output=True, text=True,
                           timeout=900)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "the smoke test took longer than 900 s"}
    line = [x for x in p.stdout.splitlines() if x.startswith("SMOKE ")]
    return json.loads(line[-1][6:]) if line else {"ok": False, "error": (p.stderr or "no output")[-800:]}


def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def endpoint_free():
    """True when the endpoint runs and queues fewer than 2 requests in total (vLLM /metrics); waits otherwise."""
    for _ in range(360):
        try:
            with urllib.request.urlopen(METRICS, timeout=20) as r:
                t = r.read().decode()
            n = sum(float(x) for x in re.findall(r"^vllm:num_requests_(?:running|waiting)\{[^}]*\}\s+([0-9.e+]+)", t, re.M))
            if n < 2:
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(20)
    raise RuntimeError("endpoint busy (2 or more requests) or metrics unreadable for 2 hours")


def chat(messages, seed, max_tokens):
    body = {"model": MODEL, "temperature": 0.7, "top_p": 0.95, "max_tokens": max_tokens, "seed": seed,
            "chat_template_kwargs": {"enable_thinking": False}, "messages": messages}
    err = None
    for _ in range(3):
        try:
            endpoint_free()
            txt = post(LLM, body, 900)["choices"][0]["message"]["content"]
            return re.sub(r"<think>.*?</think>", "", txt, flags=re.S)
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(30)
    raise RuntimeError(f"LLM failed: {err}")


def norm(s):
    return re.sub(r"\s+", " ", s or "").strip().lower()


SYSTEM = f"""You are a deep-learning researcher. Your task is to improve the best CIFAR-10 network we have trained \
from scratch: the model below reaches {float((BAR / "base_acc.txt").read_text()) * 100:.2f}% test accuracy after exactly \
one training epoch (mean of 10 trainings). It is a fractal network found by an LLM designer. You improve it with \
architecture ideas you find on the web: new blocks, attention, normalisation, activation, downsampling, multi-branch or \
fractal structures, or any other technique that recent research reports. Make a substantial, well-founded change based \
on the pages you are given, not a small cosmetic edit. Many designs may fail and that is acceptable: what matters is \
that the designs bring real new ideas from the web, and that some of them are better after exactly one epoch.
FIXED (checked automatically): supported_hyperparameters, train_setup and learn stay exactly as in the given code, \
character for character (training: AdamW, a cosine schedule within the one epoch, batch 128). Keep the constructor \
Net(in_shape, out_shape, prm, device) and forward(x). No pretrained weights, no torchvision models, at most 5,000,000 \
parameters; derive sizes from in_shape (32x32 images). Use only PyTorch. The design must differ clearly from existing \
networks (code similarity to every dataset network at most 0.90).
Return the complete file in one <nn></nn> block, a short <reason></reason> (which technique, from which page, why it \
should help), and <evidence>[{{"change": "...", "page": "P2", "quote": "..."}}]</evidence> with, for every change, a quote \
copied EXACTLY, character for character, from that page (20 to 300 characters). Quotes are checked against the pages; \
a design without a verified quote is rejected."""
USER = "THE MODEL TO IMPROVE:\n<nn>\n" + REC.strip() + "\n</nn>\n"
if HIST:
    tried = [h for h in HIST if h.get("acc") is not None]
    USER += "\nIDEAS ALREADY TRIED IN THIS STUDY (one-epoch test accuracy of one training; choose a DIFFERENT technique):\n" + "\n".join(
                f"- {h['idea'][:200]}: {h['acc']:.2f}%" for h in tried[-60:]) + "\n"
    if tried:
        best = max(tried, key=lambda h: h["acc"])
        USER += f"\nYOUR BEST DESIGN SO FAR ({best['acc']:.2f}%):\n<nn>\n{best['code'].strip()}\n</nn>\n"
QUERY_ASK = ("Before you design, decide which NEW technique (not in the list of ideas already tried) you want to use and "
             "write two web search queries that will find "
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
                err = "this architecture is the base's or an earlier design's; make a real change"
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
    (d / "prm_source.txt").write_text(f"E23 r{RND}: settings of the base\n")
    shutil.copy2(BAR / "dataframe.df", d / "dataframe.df")
    if ARM == "web":
        (d / "evidence.json").write_text(json.dumps(evidence, indent=1))
    n_ok += 1
    print(f"{ARM} r{RND} B{k}: ok ({attempts[-1].get('params', 0):,} params"
          + (f", {len(evidence)} verified quotes" if ARM == "web" else "") + ")", flush=True)
print(f"[e23] done {ARM} round {RND}: {n_ok}/{SAMPLES} valid")
