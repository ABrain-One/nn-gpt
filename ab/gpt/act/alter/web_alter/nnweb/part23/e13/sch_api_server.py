"""sch without a browser, for E13 on .57 (no Xvfb there and no sudo to install it).

Serves the same POST /sch endpoint as ab.sch.run, but only with sch's own API path (run_api_option: DuckDuckGo,
Semantic Scholar, Wikipedia, Brave only if configured; full-text enrichment of the pages) and sch's reranker. The
browser engines of ab.sch.run are skipped. The sch code is imported unchanged from ~/sch. Listens on 127.0.0.1 only.
Usage (sch's venv): PYTHONPATH=~/sch python sch_api_server.py [port]"""
import sys

import uvicorn
from fastapi import FastAPI

from ab.sch.dto.Info import result_dict
from ab.sch.dto.Quest import Quest
from ab.sch.option_api import run_api_option
from ab.sch.reranker import rerank
from ab.sch.util.Logger import ab_logger

app = FastAPI()


@app.post("/sch")
async def sch(quest: Quest):
    if not quest.q:
        return result_dict([])
    page_infos = []
    await run_api_option(quest, page_infos)
    try:
        page_infos = [r.result for r in rerank(quest.q, page_infos, strategy="hybrid")]
    except Exception as exc:  # noqa: BLE001  (same fallback as ab.sch.run)
        ab_logger.warning(f"[rerank] failed, returning unranked: {exc}")
    return result_dict(page_infos)


@app.get("/health")
async def health():
    return {"status": "ok", "mode": "api-only"}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]) if len(sys.argv) > 1 else 8007, log_level="warning")
