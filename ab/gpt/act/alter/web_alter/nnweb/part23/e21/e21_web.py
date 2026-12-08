"""E21 web evidence (no training): retrieve, read and verify web sources once, then freeze them for the web arm.

Usage (on .57, plain python3, sch on localhost:8007): python3 e21_web.py QUERIES.txt CATALOG.json OUT_DIR
1. Search: every line of QUERIES.txt (fixed in E21_protocol.md) goes to sch (POST /sch, n 8, text only). All pages are
   kept in OUT_DIR/pages.jsonl (url, query, text), duplicates by URL once.
2. Read: for every page with at least 200 characters, the cluster LLM (qwen38-27b, temperature 0, thinking off, one
   request at a time) lists facts that help choose torchvision backbones and fine-tuning settings for CIFAR-10, as JSON
   [{"backbone": torchvision name or null, "kind": "accuracy"|"setting"|"other", "claim": str, "quote": str}].
3. Verify: a fact is kept only if its quote (whitespace-normalised, case-insensitive, at least 20 characters) is a
   substring of the page text and its backbone is null or one of the catalog's names. Kept facts get ids F1, F2, ... in
   page order and are written to OUT_DIR/evidence.json with url and quote; rejected ones to rejected.jsonl with the
   reason. The md5 of evidence.json is printed; it is fixed before any E21 generation.
Refuses to write into an existing OUT_DIR.
"""
import hashlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

QF, CAT, OUT = (Path(a).expanduser() for a in sys.argv[1:4])
if OUT.exists():
    sys.exit(f"{OUT} exists")
import os  # noqa: E402
SCH = os.environ.get("E21_SCH", "http://localhost:8007/sch")  # env overrides for the container test only
LLM = os.environ.get("E21_LLM", "http://132.187.14.67:30005/v1/chat/completions")
MODEL = "qwen38-27b"
NAMES = sorted(k for k in json.loads(CAT.read_text()) if not k.startswith("_"))
PAGE_CHARS = 12000


def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def norm(s):
    return re.sub(r"\s+", " ", s or "").strip().lower()


SYSTEM = """You read one web page for a study that fine-tunes ImageNet-pretrained torchvision backbones on CIFAR-10 \
(images resized to 256, a simple head joins two backbones). List the facts on this page that help to choose which \
torchvision backbones to combine and how to fine-tune them: reported CIFAR-10 (or other transfer) accuracies of named \
backbones, comparisons between backbones, and fine-tuning settings (optimizer, learning rate, weight decay, epochs) that \
the page reports. Every fact needs a quote copied EXACTLY, character for character, from the page (20 to 300 \
characters). Use the torchvision model name in "backbone" when the fact is about one of these models, otherwise null: \
@NAMES@. Answer with a JSON list only, for example [{"backbone": "convnext_tiny", "kind": "accuracy", "claim": "...", \
"quote": "..."}]. If the page has no such fact, answer []."""


def read(page):
    body = {"model": MODEL, "temperature": 0, "max_tokens": 2048, "seed": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": SYSTEM.replace("@NAMES@", ", ".join(NAMES))},
                         {"role": "user", "content": f"URL: {page['url']}\n\nPAGE TEXT:\n{page['text'][:PAGE_CHARS]}"}]}
    for attempt in range(3):
        try:
            txt = post(LLM, body, 600)["choices"][0]["message"]["content"]
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            m = re.search(r"\[.*\]", txt, re.S)
            return json.loads(m.group(0)) if m else [], None
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
            time.sleep(20)
    return [], err


OUT.mkdir(parents=True)
queries = [q.strip() for q in QF.read_text().splitlines() if q.strip() and not q.startswith("#")]
pages, seen = [], set()
with open(OUT / "pages.jsonl", "w") as fp:
    for q in queries:
        try:
            items = post(SCH, {"q": q, "n": 8, "with_html": False, "lang": "en"}, 600).get("items", [])
        except Exception as e:  # noqa: BLE001
            print(f"search failed: {q!r}: {e}", flush=True)
            items = []
        new = 0
        for it in items:
            u = it.get("url")
            if not u or u in seen:
                continue
            seen.add(u)
            p = {"url": u, "query": q, "text": it.get("text") or ""}
            pages.append(p)
            fp.write(json.dumps(p) + "\n")
            new += 1
        print(f"query {len(pages):3d} pages total, +{new}: {q}", flush=True)
facts, rejected = [], []
for i, p in enumerate(pages, 1):
    if len(p["text"]) < 200:
        continue
    got, err = read(p)
    if err:
        rejected.append({"url": p["url"], "reason": f"reader failed: {err}"})
    text = norm(p["text"][:PAGE_CHARS])
    for f in got if isinstance(got, list) else []:
        if not isinstance(f, dict):
            continue
        q, b = str(f.get("quote") or ""), f.get("backbone")
        why = ("quote shorter than 20 characters" if len(norm(q)) < 20 else
               "quote not on the page" if norm(q) not in text else
               f"unknown backbone {b}" if b not in (None, "null") and b not in NAMES else "")
        rec = {"url": p["url"], "backbone": None if b in (None, "null") else b, "kind": f.get("kind"),
               "claim": str(f.get("claim") or "")[:400], "quote": q[:300]}
        if why:
            rejected.append({**rec, "reason": why})
        else:
            facts.append(rec)
    print(f"read {i}/{len(pages)}: kept {len(facts)}, rejected {len(rejected)}", flush=True)
for k, f in enumerate(facts, 1):
    f["id"] = f"F{k}"
(OUT / "evidence.json").write_text(json.dumps(facts, indent=1))
with open(OUT / "rejected.jsonl", "w") as fr:
    fr.writelines(json.dumps(r) + "\n" for r in rejected)
md5 = hashlib.md5((OUT / "evidence.json").read_bytes()).hexdigest()[:8]
by = {}
for f in facts:
    by[f["backbone"] or "-"] = by.get(f["backbone"] or "-", 0) + 1
print(f"{len(pages)} pages, {len(facts)} verified facts, {len(rejected)} rejected; evidence.json md5 {md5}")
print("facts per backbone: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items(), key=lambda kv: -kv[1])))
