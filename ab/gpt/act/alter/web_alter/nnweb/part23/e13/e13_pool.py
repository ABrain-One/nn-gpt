"""E13 web pool: architectures that published sources report to train well on CIFAR-10 in few epochs.

The queries are fixed and NOT network-specific, so the pool is shared by all networks. Search via sch (same service
as E11/E12), relevance filter (page mentions CIFAR at least twice, at least 500 characters, not a generic page),
then the reader (Qwen, temperature 0, thinking off) extracts from each page up to 2 architectures described concretely
enough to implement, with a verbatim quote, the reported result and the training tricks the page credits (listed
separately: training cannot be changed in LEMUR). An entry is kept only if its quote is on the page (grounding) and its
layout has at least 20 words. Writes OUT/pool.json, OUT/pages.jsonl, OUT/details.jsonl, OUT/run_meta.json.
Usage: python e13_pool.py --out DIR --vllm_url URL --vllm_model M [--sch_url URL] [--n 8]"""
import argparse
import hashlib
import json
import re
import time
import urllib.request
from datetime import datetime
from pathlib import Path

QUERIES = [
    "fastest CIFAR-10 training network architecture",
    "DAWNBench CIFAR-10 ResNet-9 architecture",
    "airbench CIFAR-10 speedrun network architecture",
    "how to train your ResNet CIFAR-10 fast",
    "CIFAR-10 94% accuracy in seconds architecture",
    "efficient CNN architecture CIFAR-10 few epochs",
    "small CNN high accuracy CIFAR-10 few parameters",
    "fast convergence convolutional network CIFAR-10 training from scratch",
    "lightweight network CIFAR-10 under 1M parameters accuracy",
    "CIFAR-10 training speed record architecture",
]
GENERIC = re.compile(r"(wikipedia\.org|youtube\.com|facebook\.com|twitter\.com|x\.com/|linkedin\.com|reddit\.com/r/\w+/?$)",
                     re.I)
SYSTEM = "You read web pages about neural networks and answer only with JSON."
READ = """Below is an excerpt from a web page ({url}).

Using ONLY this excerpt, list up to 2 neural network architectures for CIFAR-10 image classification that the \
excerpt describes concretely enough to implement them (layers or blocks, widths, depth, where it downsamples, \
normalization, activation, pooling, head). Ignore architectures that are only named without their structure.
For each architecture give:
- "name": its name as on the page,
- "layout": a precise description of the architecture in at most 120 words, only from the excerpt,
- "quote": a quote of at most 25 words from the excerpt that describes the architecture, word for word,
- "result": the accuracy, epochs or training time the excerpt reports for it, or "",
- "tricks": training methods the excerpt credits for the result (optimizer, schedule, augmentation, label \
smoothing, test-time augmentation, ...), or "".
Answer ONLY with JSON: {{"items": [{{"name": "...", "layout": "...", "quote": "...", "result": "...", "tricks": "..."}}]}}. \
If the excerpt describes no such architecture, answer {{"items": []}}.

=== EXCERPT ===
{text}"""


def http(url, body, timeout=900):
    req = urllib.request.Request(url, headers={"Content-Type": "application/json"}, data=json.dumps(body).encode())
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def parse_json(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    s = text.find("{")
    if s < 0:
        return None
    depth = 0
    for i in range(s, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            try:
                return json.loads(text[s:i + 1])
            except json.JSONDecodeError:
                return None
    return None


def excerpt(text, limit=6000):
    paras = [p.strip() for p in re.split(r"\n+", text) if len(p.strip()) > 30]
    key = re.compile(r"cifar|conv|layer|block|residual|resnet|channel|stride|pool|batchnorm|batch norm|width|depth|"
                     r"architecture|kernel|downsampl|whiten|activation|relu|gelu|network", re.I)
    out, total = [], 0
    for p in paras:
        if key.search(p):
            if total + len(p) > limit:
                break
            out.append(p)
            total += len(p)
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--vllm_url", required=True)
    ap.add_argument("--vllm_model", required=True)
    ap.add_argument("--sch_url", default="http://132.187.14.67:31007")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=13000)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    meta = dict(vars(a), queries=QUERIES, started=datetime.now().isoformat(timespec="seconds"),
                prompt_md5=hashlib.md5((SYSTEM + READ).encode()).hexdigest())
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    pages, seen = [], set()
    for q in QUERIES:
        try:
            items = http(a.sch_url.rstrip("/") + "/sch", {"q": q, "n": a.n, "with_html": False, "lang": "en"}).get("items", [])
        except Exception as e:  # noqa: BLE001
            print(f"[pool] search failed for {q!r}: {e}", flush=True)
            items = []
        for it in items:
            u = it.get("url") or ""
            if u and u not in seen:
                seen.add(u)
                pages.append(dict(url=u, text=it.get("text") or "", query=q))
        print(f"[pool] {q!r}: {len(items)} results, {len(pages)} pages so far", flush=True)
    kept_pages, pool, details = [], [], []
    with open(out / "pages.jsonl", "w") as fp:
        for p in pages:
            t = p["text"]
            why = ("generic page" if GENERIC.search(p["url"]) else "under 500 characters" if len(t) < 500
                   else "CIFAR named < 2 times" if len(re.findall(r"cifar", t, re.I)) < 2 else "")
            ex = "" if why else excerpt(t)
            if not why and len(ex) < 300:
                why = "no architecture text"
            fp.write(json.dumps(dict(url=p["url"], query=p["query"], chars=len(t), dropped=why)) + "\n")
            if not why:
                kept_pages.append(dict(url=p["url"], query=p["query"], text=ex))
    print(f"[pool] {len(pages)} pages, {len(kept_pages)} pass the filter", flush=True)
    names = set()
    for i, p in enumerate(kept_pages):
        body = dict(model=a.vllm_model, temperature=0, seed=a.seed, max_tokens=2000,
                    chat_template_kwargs={"enable_thinking": False},
                    messages=[{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": READ.format(url=p["url"], text=p["text"])}])
        try:
            r = http(a.vllm_url.rstrip("/") + "/chat/completions", body)
            ans = r["choices"][0]["message"]["content"] or ""
        except Exception as e:  # noqa: BLE001
            ans = ""
            print(f"[pool] reader failed on {p['url']}: {e}", flush=True)
        items = (parse_json(ans) or {}).get("items", []) or []
        for it in items[:2]:
            q, lay = norm(it.get("quote")), str(it.get("layout") or "")
            dec = ("quote not on page" if len(q.split()) < 3 or q not in norm(p["text"])
                   else "layout under 20 words" if len(lay.split()) < 20
                   else "duplicate" if norm(it.get("name")) + "|" + norm(lay)[:80] in names else "kept")
            details.append(dict(url=p["url"], query=p["query"], decision=dec, **{k: it.get(k) for k in
                                ("name", "layout", "quote", "result", "tricks")}))
            if dec == "kept":
                names.add(norm(it.get("name")) + "|" + norm(lay)[:80])
                pool.append(dict(id=f"A{len(pool) + 1:02d}", url=p["url"], name=it.get("name"), layout=lay,
                                 quote=it.get("quote"), result=it.get("result") or "", tricks=it.get("tricks") or ""))
        print(f"[pool] page {i + 1}/{len(kept_pages)}: {len(items)} items, pool {len(pool)}", flush=True)
        time.sleep(0.2)
    with open(out / "details.jsonl", "w") as fd:
        for d in details:
            fd.write(json.dumps(d) + "\n")
    (out / "pool.json").write_text(json.dumps(pool, indent=1))
    meta.update(finished=datetime.now().isoformat(timespec="seconds"), pages=len(pages), kept_pages=len(kept_pages),
                pool=len(pool))
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[pool] done: {len(pool)} architectures from {len(kept_pages)} pages -> {out}/pool.json", flush=True)


if __name__ == "__main__":
    main()
