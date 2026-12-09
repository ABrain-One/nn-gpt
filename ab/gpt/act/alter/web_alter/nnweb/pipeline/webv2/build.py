"""Web information v2 (PILOT, branch web-v2): suggestions with a source quote and verified code.

Why (E47-E55): the v1 suggestions were 8-29-word name lists; a third of their items were unusable, none said how,
and most bad items trace to off-topic or generic retrieved pages (only 66 of 162 pages name the network family).

Per network (same procedure for all, nothing tuned on accuracy):
  1. pages    --pages cached: the pages retrieved on 7 Oct for Exp 1-3 (gist cache, same query)  -> isolates processing
              --pages search: new sch queries "<name> neural network architecture", "<name> pytorch implementation"
              --pages none:   "self" control, no web text (the LLM's own knowledge)
  2. relevance keep a page only if it names the family at least twice, has >= 500 characters and is not one of the
              generic pages; from each kept page keep the paragraphs that mention the family or architecture terms
  3. extract  the LLM lists up to 4 blocks as JSON; with web pages every block needs a quote copied from a page,
              and a block whose quote is not found in that page is dropped (grounding)
  4. filter   drop training methods, whole networks, and blocks the network already has (blocks_v2)
  5. map      the LLM maps each block to ONE real class (torch.nn or the NN-RAG index) or to none
  6. code     torch.nn: the constructor signature; NN-RAG: the extracted source with a fixed header (standard
              imports, timm's TIMM_* defaults), kept only if it imports and its class can be built on the CPU
              (check_block); a forward pass on a dummy input is recorded
v2c (pilot review of cached/cached2/self, 16 Oct): class names are split into words before matching (SEBlock ->
"se block"; v2b matched "seblock" inside "DenseBlock"), normalization/convolution match norm/conv, a name of 3+ words
also matches its acronym (CBAM); NN-RAG names defined in more than one file are left out (NN-RAG picks the first
match by name, so the implementation could not be controlled: 15 different `Attention` classes); the map step sees
each candidate's source file and description and must reject classes from unrelated tasks (v2b mapped "recurrent
layer" to RAFT's optical-flow RecurrentBlock); the stage-1 text says which input shape the block was checked on;
--pages_from reuses the raw pages of an earlier run (frozen retrieval).
v2d (same review): a quote that exists in the page is not yet evidence. The v2c quotes were 2-5-word fragments that
only repeated the block name ("Convolutional Block Attention Module", "a recurrent layer"), and one said the opposite
("VGG does not usually leverage Local Response Normalization"). Now the whole page sentence that contains the quote is
taken, and a separate LLM call judges whether that sentence supports adding the block (supports / contradicts /
unrelated); only "supports" is kept, and the stage-1 evidence is the full sentence.
v2e: a block whose mapped class the network already has is dropped as present (v2d kept "1x1 convolutional
layer" -> nn.Conv2d for GoogLeNet).
v2f: whole networks are not offered as classes (self mapped "InceptionModule" to InceptionV3), an NN-RAG block
must pass the forward check on a test input (SEModule had been mapped to the channels-last SqueezeExciteCl), and
two items of one network that map to the same class count once.
v2g: stage 1 sees the target class first, then the helpers it uses directly (NN-RAG puts all dependencies first:
for CbamModule the first 60 lines were unrelated timm activations and the class itself was never shown).
v2h (search pilot, E-diag): since v2d the quote only points to the sentence that is judged, so 2 words are enough
(32 of 37 quote drops were 2-word quotes found on the page) and the quote is looked up on all kept pages; output
activations (Softmax, Sigmoid) are not offered as blocks; "LR-ASPP" no longer matches the training filter. Frozen.
Writes OUT/extra_info_v2.json ({nn: text for stage 1}), OUT/details.jsonl (pages, items, every decision),
OUT/pages/<nn>.json (pages used, with links) and prints a quality report comparable to E50.
No GPU. Usage:
  python -m ab.gpt.util.knowledge.webv2.build --set SET.csv --out DIR --pages cached|search|none --vllm_url URL
"""
import argparse
import hashlib
import inspect
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from ab.gpt.util.knowledge.blocks_v2 import already_present, block_inventory

REPO = Path(__file__).resolve().parents[5]
GIST_CACHE = Path.home() / "gist" / ".cache"
RAG_PY = Path.home() / "venv_rag" / "bin" / "python"
RAG_DB = Path.home() / ".cache" / "nn-rag" / "index.db"

NAMES = {"DPN": ("Dual Path Network DPN", r"\bdpn|dual path"), "UNet2D": ("U-Net", r"\bu-?net"),
         "InceptionV3": ("Inception-v3", r"inception"), "VisionTransformer": ("Vision Transformer ViT", r"vision transformer|\bvit\b"),
         "SwinTransformer": ("Swin Transformer", r"\bswin"), "MaxVit": ("MaxViT", r"maxvit"),
         "BayesianNet": ("Bayesian neural network", r"bayesian"), "ComplexNet": ("complex-valued neural network", r"complex.?valued|complexnet"),
         "MNASNet": ("MnasNet", r"mnasnet"), "ICNet": ("ICNet", r"icnet")}
GENERIC = re.compile(r"wikipedia\.org/wiki/(CIFAR-10|Convolutional_neural_network|Neural_architecture_search)|"
                     r"docs\.pytorch\.org/vision/stable/generated/torchvision\.datasets|kaggle\.com/c/cifar-10")
ARCH = re.compile(r"block|layer|module|attention|residual|convolution|normali[sz]ation|bottleneck|skip|pooling|"
                  r"activation|depthwise|squeeze|architecture", re.I)
TRAIN = re.compile(r"weight decay|learning rate|(?<![\w-])lr(?![\w-])|optimi[sz]er|\bsgd\b|\badam|augment|epoch|batch size|schedul|"
                   r"warm-?up|label smoothing|mixup|cutmix|cutout|pre-?train|transfer learning|fine-?tun|mean teacher|"
                   r"distillation|regulari[sz]ation\b(?! layer)|early stopping|ensembl", re.I)
NETWORK = re.compile(r"^(resnet|resnext|vgg|densenet|mobilenet|efficientnet|convnext|swin|vit|vision transformer|"
                     r"googlenet|alexnet|shufflenet|squeezenet|regnet|mnasnet|dpn|u-?net|maxvit|inception-?v\d|"
                     r"xception|darknet|yolo)[\w\- ]*(-tiny|-small|-base|-large|\d+)?$", re.I)
WHOLE_NET = re.compile(r"(Net|Transformer|Former|Vit|ViT|NeXt|^MlpMixer|^ConvMixer)(V\d+)?(_\w+)?$")
PART = re.compile(r"Block|Layer|Stage|Module|Unit|Adapter|Features|Encoder|Builder|Extractor")
OUTPUT_ACT = {"nn.Softmax", "nn.Softmax2d", "nn.LogSoftmax", "nn.Softmin", "nn.Sigmoid"}  # the loss already applies them
STOP = {"block", "blocks", "layer", "layers", "module", "modules", "network", "networks", "add", "the", "and", "with",
        "for", "unit", "units", "mechanism", "mechanisms", "connection", "connections", "based", "deep", "neural"}

SYSTEM = "You extract neural network architecture information precisely and answer only with the requested JSON."
EXTRACT_WEB = """A {fam} network for CIFAR-10 image classification already has these blocks: {inv}.

Below are numbered excerpts from web pages. Using ONLY these excerpts, list up to 4 architectural building blocks \
(layers or modules) that the excerpts describe or recommend for improving the accuracy of this kind of network and \
that the network does not have yet. Do not list training methods, optimizers, data augmentation, hyperparameters or \
whole other networks. For each block copy a quote of at most 25 words from the excerpt that supports it, word for word.
Answer ONLY with JSON: {{"items": [{{"block": "<name>", "page": <excerpt number>, "quote": "<verbatim quote>", \
"why": "<one sentence>"}}]}}. If the excerpts describe no such block, answer {{"items": []}}.

=== EXCERPTS ===
{pages}"""
EXTRACT_SELF = """A {fam} network for CIFAR-10 image classification already has these blocks: {inv}.

From your own knowledge, list up to 4 architectural building blocks (layers or modules) that would most likely \
increase the accuracy of this kind of network and that it does not have yet. Do not list training methods, \
optimizers, data augmentation, hyperparameters or whole other networks.
Answer ONLY with JSON: {{"items": [{{"block": "<name>", "why": "<one sentence>"}}]}}."""
MAP = """Block suggested for a PyTorch CIFAR-10 model: "{block}" ({why})
Candidate classes (name - source: description):
{cands}
Which ONE candidate implements exactly this technique? A class from an unrelated model or task (for example optical \
flow, detection or language models) or a different technique with a similar name is not a match.
Answer ONLY with JSON: {{"class": "<one candidate name exactly as written, or none>"}}."""
SUPPORT = """Sentence from a web page: "{sentence}"

Question: does this sentence support adding the building block "{block}" to a {fam} network for image \
classification? It supports it only if it says that this block is used in {fam} or similar networks, or that it \
improves their accuracy. It contradicts it if it says the block is not used or does not help. It is unrelated if \
it only mentions the words or is about something else.
Answer ONLY with JSON: {{"verdict": "supports" or "contradicts" or "unrelated"}}."""
STEMS = {"normalization": "norm", "normalisation": "norm", "normalizations": "norm", "convolution": "conv",
         "convolutional": "conv", "convolutions": "conv"}
ACRONYM_SKIP = {"and", "the", "of", "with", "for", "a", "an"}


def family(nn):
    return nn.split("-")[0].rstrip("0123456789") if nn.startswith("DPN") else nn.split("-")[0]


def name_key(fam):
    if fam in NAMES:
        return NAMES[fam]
    return fam, re.escape(fam.lower())


def parse_json(text):
    i, j = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[i:j + 1]) if 0 <= i < j else None
    except json.JSONDecodeError:
        return None


class LLM:
    def __init__(self, url, model=None, seed=7000):
        self.base = url.rstrip("/") + ("" if url.rstrip("/").endswith("/v1") else "/v1")
        cards = self._post(None, "/models")["data"]
        self.model = model or cards[0]["id"]
        self.seed = seed

    def _post(self, body, path):
        req = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())

    def ask(self, user, max_tokens=1500):
        body = dict(model=self.model, temperature=0, seed=self.seed, max_tokens=max_tokens,
                    messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
        return self._post(body, "/chat/completions")["choices"][0]["message"]["content"] or ""


def cached_pages(nn):
    """The pages retrieved for Exp 1-3 (same query and key as build_extra_info.py / gist search_client.py)."""
    q, n = f"{nn.split('-')[0]} architecture improve accuracy CIFAR-10", 5
    p = GIST_CACHE / f"{hashlib.sha256(f'{q}|{n}'.encode()).hexdigest()}.json"
    return json.loads(p.read_text()) if p.exists() else []


def search_pages(fam, sch_url, n):
    name = name_key(fam)[0]
    out, seen = [], set()
    for q in (f"{name} neural network architecture", f"{name} pytorch implementation"):
        req = urllib.request.Request(sch_url.rstrip("/") + "/sch", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"q": q, "n": n, "with_html": False, "lang": "en"}).encode())
        with urllib.request.urlopen(req, timeout=600) as r:
            for it in json.loads(r.read()).get("items", []):
                if it.get("url") not in seen:
                    seen.add(it.get("url"))
                    out.append(dict(url=it.get("url"), text=it.get("text") or "", query=q))
    return out


def relevant(pages, fam, per_page=3000, max_pages=5):
    key = name_key(fam)[1]
    kept, dropped = [], []
    for p in pages:
        text, url = p.get("text") or "", p.get("url") or ""
        why = ("generic page" if GENERIC.search(url) else "under 500 characters" if len(text) < 500
               else "family named < 2 times" if len(re.findall(key, text.lower())) < 2 else "")
        if why:
            dropped.append(dict(url=url, reason=why))
            continue
        paras = [s.strip() for s in re.split(r"\n+", text) if len(s.strip()) > 40]
        good = [s for s in paras if re.search(key, s.lower()) or ARCH.search(s)]
        excerpt, total = [], 0
        for s in good:
            if total + len(s) > per_page:
                break
            excerpt.append(s)
            total += len(s)
        if excerpt:
            kept.append(dict(url=url, text="\n".join(excerpt)))
    return kept[:max_pages], dropped


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def grounded(item, pages):
    """-> number (1-based) of the page that contains the quote, or None. v2h: the quote is only a pointer to the
    sentence that the support check judges, so 2 words are enough, and a wrong page number is corrected (the cited
    page is tried first, then the others)."""
    q = norm(str(item.get("quote") or ""))
    if len(q.split()) < 2:
        return None
    try:
        cited = int(item.get("page"))
    except (TypeError, ValueError):
        cited = 0
    order = ([cited] if 1 <= cited <= len(pages) else []) + [i for i in range(1, len(pages) + 1) if i != cited]
    return next((i for i in order if q in norm(pages[i - 1]["text"])), None)


def sentence_of(quote, text, limit=600):
    """The page sentence that contains the quote (or the 2-3 sentences it spans)."""
    q = norm(str(quote or ""))
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    for k in (1, 2, 3):
        for i in range(len(sents)):
            window = " ".join(sents[i:i + k])
            if q and q in norm(window):
                return window[:limit]
    return str(quote or "")


def classify(item, inventory):
    b = str(item.get("block") or "").strip()
    if not b:
        return "empty"
    if TRAIN.search(b):
        return "training"
    if NETWORK.match(b.strip()):
        return "whole network"
    hit = already_present(b, inventory)
    return f"present ({hit})" if hit else "keep"


def first_doc_line(text):
    for line in (text or "").strip().splitlines():
        line = line.strip().strip('"').strip()
        if line and not line.startswith(("@", "class ", "def ")):
            return line[:120]
    return ""


def torch_nn_classes():
    """-> {"nn.X": "torch.nn built-in: <first docstring line>"}"""
    import torch.nn as nn
    return {f"nn.{n}": "torch.nn built-in: " + first_doc_line(inspect.getdoc(getattr(nn, n)))
            for n in sorted(dir(nn)) if n[:1].isupper() and inspect.isclass(getattr(nn, n))
            and issubclass(getattr(nn, n), nn.Module)}


def rag_classes():
    """-> ({name: "<repo>/<file>: <first docstring line>"} for names defined ONCE in the index, ambiguous names).
    NN-RAG extracts a block by name only and takes its first match, so for a name defined in several files
    (e.g. 15 different `Attention` classes) we cannot control which implementation is used: such names are left out."""
    if not RAG_DB.exists():
        return {}, []
    con = sqlite3.connect(RAG_DB)
    rows = con.execute("select name, repo, relpath, code from symbols where kind='class'").fetchall()
    files = {}
    for n, r, p, c in rows:
        head = (c or "").split(":", 1)[0]
        if re.search(r"(Config|Cfg|Weights|Args|Tracer)$", n) or re.search(r"Enum|NamedTuple", head) or "@dataclass" in (c or "")[:200]:
            continue                                               # configs, weight enums, helpers: not layers
        if (NETWORK.match(n) or WHOLE_NET.search(n)) and not PART.search(n):
            continue                                               # v2f: whole networks (InceptionV3, GhostNet), not blocks
        files.setdefault(n, {})[(r, p)] = c
    order = sorted((n for n in files if len(files[n]) == 1),
                   key=lambda n: (next(iter(files[n]))[0] != "pytorch/vision", len(next(iter(files[n].values())) or "")))
    out = {}
    for n in order:
        (r, p), c = next(iter(files[n].items()))
        doc = re.search(r'"""(.*?)"""', c or "", re.S)
        out[n] = f"{r.split('/')[-1]}/{p}: {first_doc_line(doc.group(1)) if doc else ''}".rstrip(": ")
    return out, sorted(n for n in files if len(files[n]) > 1)


def block_words(block):
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", str(block))    # SEBlock -> SE Block
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)                 # ResidualConnection -> Residual Connection
    return re.findall(r"[a-z0-9]+", s.lower())


def candidates(block, nn_classes, rag):
    """Classes whose name shares a word (or the acronym) with the suggested block, most shared words first."""
    words = block_words(block)
    toks = [STEMS.get(t, t) for t in words if (len(t) >= 3 or t == "se") and t not in STOP]
    se = re.compile(r"SqueezeExcit|^SE(?=[A-Z]|$)")              # case-sensitive: SEModule, not SeparableConv2d
    alias = {"se": se, "squeeze": se, "excitation": se}
    pats = list({t: alias.get(t) or re.compile(re.escape(t), re.I) for t in toks}.values())
    head = [w for w in block_words(re.sub(r"\(.*?\)", " ", str(block))) if w not in ACRONYM_SKIP]
    acro = re.compile("^" + "".join(w[0] for w in head), re.I) if len(head) >= 3 else None  # CBAM -> ^cbam
    weak = [re.compile(re.escape(t), re.I) for t in dict.fromkeys(words) if t in STOP]  # "layer" in "Layer norm": tie-break only
    if not pats and not acro:
        return []
    names = list(nn_classes) + list(rag)
    score = {}
    for n in names:
        bare = n.replace("nn.", "", 1)
        s = sum(bool(p.search(bare)) for p in set(pats)) + (2 if acro and acro.search(bare) else 0)
        score[n] = s + 0.1 * sum(bool(p.search(bare)) for p in weak) if s else 0
    return sorted((n for n in names if score[n]), key=lambda n: -score[n])[:25]


_CODE_CACHE = {}


def code_for(cls, out_dir):
    """-> (code text or None, check dict); one extraction and check per class and run."""
    if cls not in _CODE_CACHE:
        _CODE_CACHE[cls] = _code_for(cls, out_dir)
    return _CODE_CACHE[cls]


def _code_for(cls, out_dir):
    if cls.startswith("nn."):
        import torch.nn as nn
        try:
            sig = str(inspect.signature(getattr(nn, cls[3:]).__init__)).replace("(self, ", "(").replace("(self)", "()")
        except (TypeError, ValueError):
            sig = "(...)"
        return f"nn.{cls[3:]}{sig.replace(' -> None', '')}", dict(source="torch.nn", init_ok=True)
    gen = subprocess.run([str(RAG_PY), "-I", "-c", (  # -I: nn-gpt's own `ab` package must not shadow nn-rag's ab.rag
        "import sys, json\nfrom ab.rag import BlockExtractor\nfrom ab.rag.utils.path_resolver import get_generated_packages_dir\n"
        "BlockExtractor().extract_single_block(sys.argv[1], validate=False)\n"
        "p = get_generated_packages_dir() / (sys.argv[1] + '.py')\nprint('RAG_FILE ' + (str(p) if p.exists() else ''))"), cls],
        capture_output=True, text=True, timeout=900, cwd=str(Path.home()))
    path = next((l[9:].strip() for l in gen.stdout.splitlines() if l.startswith("RAG_FILE ")), "")
    if not path:
        return None, dict(source="nn-rag", error="extraction failed: " + (gen.stderr.strip().splitlines() or [""])[-1][:200])
    noise = re.compile(r"^# (Auto-generated|Dependencies are emitted|UNRESOLVED|This block may not|---- original imports|"
                       r"Standard library and external imports)|_log_api_usage_once")
    code = re.sub(r"\n{3,}", "\n\n", "\n".join(l for l in Path(path).read_text().splitlines()
                                             if not noise.search(l.strip())).strip()) + "\n"
    # NN-RAG leaves some names of the source library unresolved (pilot: `types`, timm's TIMM_* settings);
    # a fixed header supplies the standard modules and timm's own defaults, the same for every block
    env_keys = sorted(set(re.findall(r"TIMM_[A-Z_]+", code)))
    header = "import os, math, types, functools, collections\nfrom typing import *\n" + "".join(
        f"os.environ.setdefault('{k}', '0')\n" for k in env_keys)
    code = header + code
    local = out_dir / "blocks" / f"{cls}.py"
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(code)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    try:
        chk = subprocess.run([sys.executable, "-m", "ab.gpt.util.knowledge.webv2.check_block", str(local), cls],
                             capture_output=True, text=True, timeout=120, cwd=REPO, env=env)
        res = next((json.loads(l[13:]) for l in chk.stdout.splitlines() if l.startswith("CHECK_RESULT ")),
                   dict(error="no result: " + (chk.stderr.strip().splitlines() or [""])[-1][:200]))
    except subprocess.TimeoutExpired:
        res = dict(error="check timed out")
    res["source"] = "nn-rag"
    return (code if res.get("init_ok") else None), res


def block_view(code, cls, max_lines):
    """v2g: what stage 1 sees of a block. NN-RAG files put all dependencies first and the target class last (CbamModule:
    2615 lines, its first 60 lines are unrelated timm activations). Show the target class first, then the helper
    definitions it uses directly (as long as they fit), and name the rest."""
    parts, name = {}, None
    for line in code.splitlines():
        m = re.match(r"# ---- (.+?) ----$", line)
        if m:
            name = m.group(1)
            parts[name] = []
        elif name:
            parts[name].append(line)
    if not parts:  # torch.nn signature or a file without sections
        lines = [l for l in code.splitlines() if l.strip()]
        return lines[:max_lines] + (["# ... (shortened)"] if len(lines) > max_lines else [])
    short = {k: k.replace(" (target)", "").split(".")[-1] for k in parts}
    target = next((k for k in parts if k.endswith("(target)")), None) or \
        next((k for k in parts if any(l.startswith(f"class {cls}(") for l in parts[k])), list(parts)[-1])
    body = "\n".join(parts[target]).strip().splitlines()
    used = set(re.findall(r"\b\w+\b", "\n".join(body)))
    direct = [k for k in parts if k != target and short[k] in used and short[k] != cls]
    view = body[:max_lines]
    shown = []
    for k in direct:
        sec = "\n".join(parts[k]).strip().splitlines()
        if len(view) + len(sec) + 1 > max_lines:
            continue
        view += [""] + sec
        shown.append(short[k])
    rest = [short[k] for k in direct if short[k] not in shown]
    note = [f"# {cls}: {len(body)} lines; complete file with all dependencies: {len(code.splitlines())} lines."]
    if shown:
        note.append(f"# Helpers it uses, shown below the class: {', '.join(shown)}.")
    if rest:
        note.append(f"# Helpers it uses, not shown (implement or replace with plain torch.nn): {', '.join(rest)}.")
    if len(body) > max_lines:
        view.append("# ... (shortened)")
    return note + view


def stage1_text(items, max_lines):
    parts = []
    for i, it in enumerate(items, 1):
        src = f" (source: {it['url']})" if it.get("url") else ""
        p = [f"{i}. {it['block']}{src}: {it['why']}"]
        if it.get("quote"):
            p.append(f"   Evidence: \"{it.get('sentence') or it['quote']}\"")
        lines = block_view(it["code"], it["cls"].replace("nn.", "", 1), max_lines)
        p.append(f"   Implementation ({it['cls']}, {it.get('cls_source', '')}):\n```python\n" + "\n".join(lines) + "\n```")
        chk = it.get("check", {})
        if chk.get("source") == "nn-rag":
            shape = chk.get("input", "")
            p.append("   Checked on CPU: builds" + (
                f"; forward pass works on {'an image tensor (batch, channels, height, width)' if shape.count(',') == 3 else 'a token tensor (batch, tokens, channels)'}"
                if chk.get("forward_ok") else "; forward pass on a test input not verified") + ".")
        parts.append("\n".join(p))
    return "\n\n".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pages", choices=["cached", "search", "none"], required=True)
    ap.add_argument("--vllm_url", required=True)
    ap.add_argument("--vllm_model", default=None)
    ap.add_argument("--sch_url", default=os.environ.get("SCH_URL", "http://132.187.14.67:31007"))
    ap.add_argument("--n", type=int, default=8, help="results per sch query (search mode)")
    ap.add_argument("--max_code_lines", type=int, default=90)
    ap.add_argument("--only", default=None)
    ap.add_argument("--pages_from", default=None, help="reuse OUT/pages/<nn>.json of an earlier cached/search run")
    a = ap.parse_args()
    if a.pages_from and a.pages == "none":
        sys.exit("[webv2] --pages_from needs --pages cached or search")

    import ab.nn.api as api
    import pandas as pd
    out = Path(a.out).expanduser()
    if out.exists():
        sys.exit(f"[webv2] {out} exists -- choose another --out")
    out.mkdir(parents=True)
    (out / "pages").mkdir()
    names = pd.read_csv(a.set)["nn"].tolist()
    if a.only:
        names = [n for n in names if n in a.only.split(",")]
    d = api.data(only_best_accuracy=True, task="img-classification", dataset="cifar-10").drop_duplicates("nn").set_index("nn")
    llm = LLM(a.vllm_url, a.vllm_model)
    nn_names, (rag, rag_ambiguous) = torch_nn_classes(), rag_classes()
    described = {**nn_names, **rag}
    meta = dict(vars(a), started=time.strftime("%Y-%m-%dT%H:%M:%S"), model=llm.model, rag_classes=len(rag),
                rag_ambiguous_left_out=len(rag_ambiguous), version="v2h",
                prompts_md5=hashlib.md5((SYSTEM + EXTRACT_WEB + EXTRACT_SELF + MAP + SUPPORT).encode()).hexdigest())
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[webv2] v2h | pages={a.pages}{' from ' + a.pages_from if a.pages_from else ''} | {len(names)} networks | "
          f"model {llm.model} | NN-RAG classes {len(rag)} (ambiguous names left out {len(rag_ambiguous)})", flush=True)
    extra = {}
    for nn in names:
        fam = family(nn)
        inv = block_inventory(d.loc[nn, "nn_code"])
        rec = dict(nn=nn, family=fam, inventory=list(inv), mode=a.pages)
        if a.pages == "none":
            pages, rec["dropped_pages"] = [], []
            prompt = EXTRACT_SELF.format(fam=fam, inv=", ".join(b.rstrip("*") for b in inv))
        else:
            if a.pages_from:  # the same raw pages as an earlier run (frozen retrieval)
                saved = Path(a.pages_from).expanduser() / "pages" / f"{nn}.json"
                raw = json.loads(saved.read_text()) if saved.exists() else []
            else:
                raw = cached_pages(nn) if a.pages == "cached" else search_pages(fam, a.sch_url, a.n)
            (out / "pages" / f"{nn}.json").write_text(json.dumps(raw, ensure_ascii=False))
            pages, rec["dropped_pages"] = relevant(raw, fam)
            rec.update(pages_retrieved=len(raw), pages_kept=[p["url"] for p in pages])
            prompt = EXTRACT_WEB.format(fam=fam, inv=", ".join(b.rstrip("*") for b in inv),
                                        pages="\n\n".join(f"[{i}] {p['url']}\n{p['text']}" for i, p in enumerate(pages, 1)))
        items = []
        if a.pages == "none" or pages:  # no relevant page -> no web suggestion (never the LLM's own knowledge)
            answer = llm.ask(prompt)
            js = parse_json(answer)
            rec.update(answer=answer, json_ok=isinstance(js, dict))
            items = [it for it in (js or {}).get("items", []) if isinstance(it, dict)][:4]
        final, done = [], []
        for it in items:
            it = dict(it)
            done.append(it)
            if a.pages != "none":
                found = grounded(it, pages)
                it["grounded"] = found is not None
                if found and str(found) != str(it.get("page")):
                    it["page_cited"], it["page"] = it.get("page"), found
                it["url"] = pages[found - 1]["url"] if found else None
                if not it["grounded"]:
                    it["decision"] = "dropped: quote not found in the page"
                    continue
            c = classify(it, inv)
            if c != "keep":
                it["decision"] = f"dropped: {c}"
                continue
            if a.pages != "none":
                it["sentence"] = sentence_of(it["quote"], pages[int(it["page"]) - 1]["text"])
                v = str((parse_json(llm.ask(SUPPORT.format(sentence=it["sentence"], block=it["block"], fam=fam),
                                            max_tokens=50)) or {}).get("verdict") or "").strip().lower()
                it["support"] = v
                if v != "supports":
                    it["decision"] = f"dropped: quote does not support the block ({v or 'no answer'})"
                    continue
            cands = candidates(str(it["block"]), nn_names, rag)
            it["candidates"] = cands
            cls = None
            if cands:
                cls = str((parse_json(llm.ask(MAP.format(block=it["block"], why=it.get("why", ""),
                                                         cands="\n".join(f"- {c} - {described[c]}" for c in cands)),
                                              max_tokens=100)) or {}).get("class") or "none").strip()
            if not cls or cls.lower() == "none" or cls not in cands:
                it["decision"] = f"dropped: no matching class ({cls})"
                continue
            if cls.replace("nn.", "", 1) in {x.rstrip("*") for x in inv}:  # v2e: e.g. "1x1 conv layer" -> nn.Conv2d
                it.update(cls=cls, decision="dropped: present (mapped class already in the network)")
                continue
            if cls in OUTPUT_ACT:                                         # v2h: output activation, not a block
                it.update(cls=cls, decision="dropped: output activation")
                continue
            if cls in {f["cls"] for f in final}:                          # v2f: two items -> the same class
                it.update(cls=cls, decision="dropped: duplicate class")
                continue
            code, chk = code_for(cls, out)
            it.update(cls=cls, cls_source=described[cls].split(":")[0], check=chk)
            if not code:
                it["decision"] = "dropped: code not usable"
                continue
            if chk.get("source") == "nn-rag" and not chk.get("forward_ok"):  # v2f: e.g. channels-last SqueezeExciteCl
                it["decision"] = "dropped: forward pass failed"
                continue
            it.update(code=code, decision="kept")
            final.append(it)
        rec["items"] = done
        with open(out / "details.jsonl", "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if final:
            extra[nn] = stage1_text(final, a.max_code_lines)
            (out / "extra_info_v2.json").write_text(json.dumps(extra, indent=1, ensure_ascii=False))
        print(f"{nn[:24]:24s} pages kept {len(rec.get('pages_kept', []))} | items {len(items)} | kept {len(final)}: "
              + ", ".join(f"{it['block']} -> {it['cls']}" for it in final), flush=True)
    report(out)


def report(out):
    recs = [json.loads(l) for l in open(out / "details.jsonl")]
    items = [it for r in recs for it in r["items"]]
    dec = {}
    for it in items:
        k = it.get("decision", "?").split(" (")[0]
        dec[k] = dec.get(k, 0) + 1
    kept = [it for it in items if it.get("decision") == "kept"]
    src = {s: sum(it["check"].get("source") == s for it in kept) for s in ("torch.nn", "nn-rag")}
    fwd = sum(bool(it["check"].get("forward_ok")) for it in kept if it["check"].get("source") == "nn-rag")
    lines = [f"networks {len(recs)} | with at least one kept block {sum(any(i.get('decision') == 'kept' for i in r['items']) for r in recs)}",
             f"items proposed {len(items)} | kept {len(kept)} (torch.nn {src['torch.nn']}, NN-RAG {src['nn-rag']}, "
             f"of which forward pass ok {fwd})",
             "decisions: " + ", ".join(f"{k} {v}" for k, v in sorted(dec.items(), key=lambda kv: -kv[1]))]
    if any("pages_retrieved" in r for r in recs):
        lines.insert(1, f"pages retrieved {sum(r.get('pages_retrieved', 0) for r in recs)} | kept after relevance filter "
                        f"{sum(len(r.get('pages_kept', [])) for r in recs)} | networks with no relevant page "
                        f"{sum(not r.get('pages_kept') for r in recs)}")
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
