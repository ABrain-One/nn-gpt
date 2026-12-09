"""Exp 9, step 1: fresh web blocks for the networks with the frozen webv2 builder (v2h, commit 9969b039).
Two changes, both made before any Exp 9 generation and without looking at any accuracy:
  1. thinking is switched off per request (Qwen3.8 is a thinking model; the builder was written for Llama);
  2. the search asks how to improve the network, not what it is. With v2h's queries ("<name> neural network
     architecture", "<name> pytorch implementation") the ResNet test (3 Nov) found 5 relevant pages that only
     describe ResNet, and the LLM correctly listed no block. New queries: the Exp 1-3 query
     "<name> architecture improve accuracy CIFAR-10" and "how to improve <name> architecture".
Run from ~/nn-gpt with the venv active and the GPU hidden (the builder needs no GPU; Exp 8 keeps it)."""
import json
import urllib.request

from ab.gpt.util.knowledge.webv2 import build as b


def ask(self, user, max_tokens=1500):
    body = dict(model=self.model, temperature=0, seed=self.seed, max_tokens=max_tokens,
                messages=[{"role": "system", "content": b.SYSTEM}, {"role": "user", "content": user}],
                chat_template_kwargs={"enable_thinking": False})
    return self._post(body, "/chat/completions")["choices"][0]["message"]["content"] or ""


def search_pages(fam, sch_url, n):
    name = b.name_key(fam)[0]
    out, seen = [], set()
    for q in (f"{name} architecture improve accuracy CIFAR-10", f"how to improve {name} architecture"):
        req = urllib.request.Request(sch_url.rstrip("/") + "/sch", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"q": q, "n": n, "with_html": False, "lang": "en"}).encode())
        with urllib.request.urlopen(req, timeout=600) as r:
            for it in json.loads(r.read()).get("items", []):
                if it.get("url") not in seen:
                    seen.add(it.get("url"))
                    out.append(dict(url=it.get("url"), text=it.get("text") or "", query=q))
    return out


b.LLM.ask = ask
b.search_pages = search_pages
b.main()
