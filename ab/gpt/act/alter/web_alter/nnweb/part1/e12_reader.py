"""E12 reader (5 Nov, pre-registered before any E12 retrieval): architecture CHANGES for one network, from web pages
(--pages search) or from the LLM's own knowledge (--pages none), for the setting the networks are judged in.

Reuses the frozen webv2 builder (v2h, commit 9969b039) for everything except the two prompts and the bookkeeping:
search (sch), relevance filter, grounding of the quote on the kept pages, the page sentence of the quote, the
training/whole-network filters, the support check, the mapping of a named layer to ONE real class (torch.nn or
NN-RAG), the code extraction and the CPU check of NN-RAG blocks. Thinking is off per request (Qwen3.8).
Differences to E11 (why: E11, 5 Nov):
  1. the prompts name the setting (CIFAR-10, 32x32, trained from scratch for 2 epochs, judged by the test accuracy
     after them) and ask for CHANGES: add a layer or module, replace one (activation, normalization, pooling, a block)
     or modify one (kernel size or stride of the stem, where the network downsamples). E11's builder only offered
     NEW blocks, so the changes that worked in E6/E10 (SiLU, 3x3 stem, AvgPool stem, stage layout) were filtered out.
  2. up to 3 kept changes per network and arm, not one; the web search runs in up to 4 rounds of fixed queries and
     stops for a network once it has 3 kept changes.
Rules per item (same for both arms except quote and support, which need a page):
  web: the quote must be on a kept page (grounding) and the LLM must judge its sentence to support the change;
  both: no training methods or hyperparameters (the builder's TRAIN filter on the change and the layer name), no
  whole network (NETWORK filter on the layer name); a named layer is mapped to one real class; kind "add" needs a
  class the network does not have yet and usable code (NN-RAG: builds and passes a forward pass); kind "replace" or
  "modify" may use a class the network has (e.g. the first nn.Conv2d with another kernel) or none; two changes of a
  network with the same class or the same wording count once.
Writes OUT/changes.json ({nn: [change, ...]} with the note text for generation), OUT/details.jsonl (every item and
decision), OUT/pages/<nn>.json and OUT/run_meta.json.
Usage (from ~/nn-gpt, venv active, GPU hidden):
  python e12_reader.py --set SET --out DIR --pages search|none --vllm_url URL --vllm_model M [--only A,B] [--rounds 4]"""
import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

from ab.gpt.util.knowledge.webv2 import build as b
from ab.gpt.util.knowledge.blocks_v2 import block_inventory

MAX_KEEP = 3
SETTING = ("It is trained from scratch on CIFAR-10 (32x32 RGB images, 10 classes) for only 2 epochs with its own fixed "
           "hyperparameters, and it is judged by its test accuracy after these 2 epochs.")
KINDS = ("A change may add a layer or module, replace one (for example an activation, a normalization, a pooling layer "
         "or a block) or modify one (for example the kernel size or stride of the first convolution, or where the "
         "network downsamples). Do not list training methods, optimizers, data augmentation or hyperparameters, and do "
         "not replace the whole network with another network.")
FIELDS = ('"change": "<one sentence: what to change and where>", "kind": "add" or "replace" or "modify", '
          '"block": "<the layer or module the change introduces, or empty>"')
EXTRACT_WEB = """A {fam} network for CIFAR-10 image classification has these blocks: {inv}. """ + SETTING + """

Below are numbered excerpts from web pages. Using ONLY these excerpts, list up to 4 changes to the architecture of \
this network that the excerpts describe or recommend and that would most likely raise its test accuracy in this \
setting. """ + KINDS + """ For each change copy a quote of at most 25 words from the excerpt that supports it, word \
for word.
Answer ONLY with JSON: {{"items": [{{""" + FIELDS + """, "page": <excerpt number>, "quote": "<verbatim quote>", \
"why": "<one sentence>"}}]}}. If the excerpts describe no such change, answer {{"items": []}}.

=== EXCERPTS ===
{pages}"""
EXTRACT_SELF = """A {fam} network for CIFAR-10 image classification has these blocks: {inv}. """ + SETTING + """

From your own knowledge, list up to 4 changes to the architecture of this network that would most likely raise its \
test accuracy in this setting. """ + KINDS + """
Answer ONLY with JSON: {{"items": [{{""" + FIELDS + """, "why": "<one sentence>"}}]}}."""
SUPPORT = """Sentence from a web page: "{sentence}"

Question: does this sentence support making this change to a {fam} network for image classification: "{change}"? \
It supports it only if it says that this change (or the layer it introduces) is used in {fam} or similar networks, \
or that it improves their accuracy. It contradicts it if it says the change does not help. It is unrelated if it \
only mentions the words or is about something else.
Answer ONLY with JSON: {{"verdict": "supports" or "contradicts" or "unrelated"}}."""
QUERIES = {
    1: ("{n} CIFAR-10 architecture modifications", "{n} for small 32x32 images"),
    2: ("{n} faster convergence architecture change", "{n} training from scratch CIFAR-10 accuracy"),
    3: ("improve {n} accuracy CIFAR-10 activation normalization", "{n} stem downsampling small images"),
    4: ("{n} variant better accuracy fewer epochs", "{n} architecture tricks CIFAR"),
}


def ask(self, user, max_tokens=1500):
    body = dict(model=self.model, temperature=0, seed=self.seed, max_tokens=max_tokens,
                messages=[{"role": "system", "content": b.SYSTEM}, {"role": "user", "content": user}],
                chat_template_kwargs={"enable_thinking": False})
    return self._post(body, "/chat/completions")["choices"][0]["message"]["content"] or ""


b.LLM.ask = ask


def search(fam, sch_url, n, rnd):
    name = b.name_key(fam)[0]
    out, seen = [], set()
    for q in (t.format(n=name) for t in QUERIES[rnd]):
        req = urllib.request.Request(sch_url.rstrip("/") + "/sch", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"q": q, "n": n, "with_html": False, "lang": "en"}).encode())
        with urllib.request.urlopen(req, timeout=600) as r:
            for it in json.loads(r.read()).get("items", []):
                if it.get("url") not in seen:
                    seen.add(it.get("url"))
                    out.append(dict(url=it.get("url"), text=it.get("text") or "", query=q))
    return out


def key(it):
    return it.get("cls") if it.get("cls") and it["kind"] == "add" else re.sub(r"[^a-z0-9]+", " ", it["change"].lower()).strip()


def note(it):
    """Text the generator gets for one change (the block text of E11 generalised to changes)."""
    p = [f"Change: {it['change']}", f"Kind: {it['kind']}", f"Reason: {it.get('why', '')}"]
    if it.get("url"):
        p += [f"Source: {it['url']}", f"Evidence: \"{it.get('sentence') or it.get('quote')}\""]
    if it.get("code"):
        lines = b.block_view(it["code"], it["cls"].replace("nn.", "", 1), 90)
        p.append(f"Implementation ({it['cls']}, {it.get('cls_source', '')}):\n```python\n" + "\n".join(lines) + "\n```")
    elif it.get("cls"):
        p.append(f"Layer: {it['cls']} (torch.nn)")
    return "\n".join(p)


def judge(it, fam, inv, pages, llm, nn_names, rag, described, out, web):
    """Fills it['decision'] (and cls/code/sentence) for one proposed change; returns True if kept."""
    it["change"], it["kind"] = str(it.get("change") or "").strip(), str(it.get("kind") or "").strip().lower()
    it["block"] = str(it.get("block") or "").strip()
    if not it["change"] or it["kind"] not in ("add", "replace", "modify"):
        it["decision"] = "dropped: no change or unknown kind"
        return False
    if web:
        found = b.grounded(it, pages)
        it["grounded"] = found is not None
        if not found:
            it["decision"] = "dropped: quote not found in the page"
            return False
        it["page"], it["url"] = found, pages[found - 1]["url"]
    if b.TRAIN.search(it["change"]) or (it["block"] and b.TRAIN.search(it["block"])):
        it["decision"] = "dropped: training method or hyperparameter"
        return False
    if it["block"] and b.NETWORK.match(it["block"]):
        it["decision"] = "dropped: whole network"
        return False
    if web:
        it["sentence"] = b.sentence_of(it["quote"], pages[int(it["page"]) - 1]["text"])
        v = str((b.parse_json(llm.ask(SUPPORT.format(sentence=it["sentence"], change=it["change"], fam=fam),
                                      max_tokens=50)) or {}).get("verdict") or "").strip().lower()
        it["support"] = v
        if v != "supports":
            it["decision"] = f"dropped: quote does not support the change ({v or 'no answer'})"
            return False
    cls = None
    if it["block"]:
        cands = b.candidates(it["block"], nn_names, rag)
        it["candidates"] = cands
        if cands:
            cls = str((b.parse_json(llm.ask(b.MAP.format(block=it["block"], why=it.get("why", ""),
                                                         cands="\n".join(f"- {c} - {described[c]}" for c in cands)),
                                            max_tokens=100)) or {}).get("class") or "none").strip()
        if not cls or cls.lower() == "none" or cls not in cands:
            cls = None
    if it["kind"] == "add":
        if not cls:
            it["decision"] = "dropped: add without a matching class"
            return False
        if cls.replace("nn.", "", 1) in {x.rstrip("*") for x in inv}:
            it.update(cls=cls, decision="dropped: add of a class the network already has")
            return False
    if cls in b.OUTPUT_ACT:
        it.update(cls=cls, decision="dropped: output activation")
        return False
    if cls:
        code, chk = b.code_for(cls, out)
        it.update(cls=cls, cls_source=described[cls].split(":")[0], check=chk)
        if cls.startswith("nn."):
            it["code"] = None  # torch.nn: the class name is enough
        elif not code or not chk.get("forward_ok"):
            it["decision"] = "dropped: NN-RAG code not usable or forward pass failed"
            return False
        else:
            it["code"] = code
    it["decision"] = "kept"
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pages", choices=["search", "none"], required=True)
    ap.add_argument("--vllm_url", required=True)
    ap.add_argument("--vllm_model", default=None)
    ap.add_argument("--sch_url", default="http://132.187.14.67:31007")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    import ab.nn.api as api
    import pandas as pd
    out = Path(a.out).expanduser()
    if out.exists():
        sys.exit(f"[e12] {out} exists")
    (out / "pages").mkdir(parents=True)
    names = pd.read_csv(a.set)["nn"].tolist()
    if a.only:
        names = [n for n in names if n in a.only.split(",")]
    d = api.data(only_best_accuracy=True, task="img-classification", dataset="cifar-10").drop_duplicates("nn").set_index("nn")
    llm = b.LLM(a.vllm_url, a.vllm_model)
    nn_names, (rag, _) = b.torch_nn_classes(), b.rag_classes()
    described = {**nn_names, **rag}
    meta = dict(vars(a), started=time.strftime("%Y-%m-%dT%H:%M:%S"), model=llm.model, builder=b.__file__,
                prompts_md5=hashlib.md5((b.SYSTEM + EXTRACT_WEB + EXTRACT_SELF + SUPPORT + b.MAP).encode()).hexdigest(),
                queries=QUERIES, max_keep=MAX_KEEP)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    web = a.pages == "search"
    changes = {}
    for nn in names:
        fam, inv = b.family(nn), block_inventory(d.loc[nn, "nn_code"])
        invs = ", ".join(x.rstrip("*") for x in inv)
        kept, rounds = [], (range(1, a.rounds + 1) if web else [0])
        for rnd in rounds:
            rec = dict(nn=nn, family=fam, inventory=list(inv), mode=a.pages, round=rnd)
            pages = []
            if web:
                raw = search(fam, a.sch_url, a.n, rnd)
                (out / "pages" / f"{nn}_r{rnd}.json").write_text(json.dumps(raw, ensure_ascii=False))
                pages, rec["dropped_pages"] = b.relevant(raw, fam)
                rec.update(pages_retrieved=len(raw), pages_kept=[p["url"] for p in pages])
                prompt = EXTRACT_WEB.format(fam=fam, inv=invs, pages="\n\n".join(
                    f"[{i}] {p['url']}\n{p['text']}" for i, p in enumerate(pages, 1)))
            else:
                prompt = EXTRACT_SELF.format(fam=fam, inv=invs)
            items = []
            if not web or pages:
                answer = llm.ask(prompt)
                js = b.parse_json(answer)
                rec.update(answer=answer, json_ok=isinstance(js, dict))
                items = [dict(it) for it in (js or {}).get("items", []) if isinstance(it, dict)][:4]
            for it in items:
                if len(kept) >= MAX_KEEP:
                    it["decision"] = "not judged: 3 changes already kept"
                    continue
                if judge(it, fam, inv, pages, llm, nn_names, rag, described, out, web):
                    if key(it) in {key(k) for k in kept}:
                        it["decision"] = "dropped: duplicate change"
                        continue
                    it["round"] = rnd
                    kept.append(it)
            rec["items"] = items
            with open(out / "details.jsonl", "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if len(kept) >= MAX_KEEP:
                break
        if kept:
            changes[nn] = [dict(change=k["change"], kind=k["kind"], cls=k.get("cls"), round=k["round"],
                                url=k.get("url"), note=note(k)) for k in kept]
            (out / "changes.json").write_text(json.dumps(changes, indent=1, ensure_ascii=False))
        print(f"{nn[:24]:24s} kept {len(kept)}: " + " | ".join(f"{k['kind']} {k.get('cls') or '-'}: {k['change'][:50]}"
                                                         for k in kept), flush=True)
    n = sum(map(len, changes.values()))
    print(f"[e12] {a.pages}: {len(changes)} of {len(names)} networks with at least one change, {n} changes -> {out}")


if __name__ == "__main__":
    main()
