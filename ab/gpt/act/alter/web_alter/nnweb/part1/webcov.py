"""Web coverage test (3 Nov): the frozen webv2 builder (v2h, commit 9969b039) with one fixed pair of search queries
per round, thinking off per request (Qwen3.8). Round 1 = the queries of exp9_web.py (run on 3 Nov, 19:31). Rounds 2-5
are only run for networks without a kept block in an earlier round (webcov_run.sh). --round 0 = no web (--pages none),
the LLM's own knowledge with the same filters except the quote check. The query table was fixed before round 2.
Usage: python webcov.py --round R <builder arguments>"""
import json
import sys
import urllib.request

from ab.gpt.util.knowledge.webv2 import build as b

QUERIES = {
    1: ("{n} architecture improve accuracy CIFAR-10", "how to improve {n} architecture"),
    2: ("{n} improved variant higher accuracy", "{n} architecture modifications"),
    3: ("{n} ablation study architecture components", "{n} add module improves accuracy"),
    4: ("improve {n} on small images CIFAR", "{n} better building block"),
    5: ("{n} follow-up paper improvements", "{n} v2 architecture changes"),
}
i = sys.argv.index("--round")
ROUND = int(sys.argv[i + 1])
del sys.argv[i:i + 2]


def ask(self, user, max_tokens=1500):
    body = dict(model=self.model, temperature=0, seed=self.seed, max_tokens=max_tokens,
                messages=[{"role": "system", "content": b.SYSTEM}, {"role": "user", "content": user}],
                chat_template_kwargs={"enable_thinking": False})
    return self._post(body, "/chat/completions")["choices"][0]["message"]["content"] or ""


def search_pages(fam, sch_url, n):
    name = b.name_key(fam)[0]
    out, seen = [], set()
    for q in (t.format(n=name) for t in QUERIES[ROUND]):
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
