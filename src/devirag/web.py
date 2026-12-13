"""Web search providers and page fetching.

API keys come from environment variables, only when the provider that needs them is used:

- duckduckgo: none
- brave:      BRAVE_API_KEY
- searxng:    SEARXNG_URL (your instance, with the JSON format enabled)
- google:     GOOGLE_API_KEY + GOOGLE_CSE_ID (Custom Search JSON API; closed to new
              customers and being wound down by Google -- prefer another provider)
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass

import httpx

from .documents import Document, html_title, html_to_text

logger = logging.getLogger(__name__)

USER_AGENT = "DeviRAG/0.1 (+research answer engine)"


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str

    def to_document(self, engine: str) -> Document:
        return Document(self.snippet, {"source": self.url, "title": self.title, "engine": engine})


def is_web_url(url: str) -> bool:
    """Some upstream engines return relative redirect links (e.g. ``/go/v1/...``) that can
    be neither fetched nor cited; only absolute http(s) URLs are kept."""
    return url.startswith(("http://", "https://"))


class SearchError(RuntimeError):
    pass


def _env(name: str, provider: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SearchError(f"{provider} search needs the {name} environment variable")
    return value


# The "duckduckgo" engine is the `ddgs` metasearch library. When an attempt comes back empty
# (usually rate limiting), the retry goes to a different set of upstream engines.
DDGS_BACKENDS = ("auto", "brave,mojeek,yahoo", "startpage,duckduckgo,wikipedia")


async def search(
    engine: str, query: str, n: int, client: httpx.AsyncClient, attempt: int = 0
) -> list[SearchResult]:
    if engine == "duckduckgo":
        backend = DDGS_BACKENDS[attempt % len(DDGS_BACKENDS)]
        return await asyncio.to_thread(_duckduckgo, query, n, backend)
    if engine == "brave":
        return await _brave(query, n, client)
    if engine == "searxng":
        return await _searxng(query, n, client)
    if engine == "google":
        return await _google(query, n, client)
    raise ValueError(f"Unsupported search engine: {engine}")


def _duckduckgo(query: str, n: int, backend: str = "auto") -> list[SearchResult]:
    from ddgs import DDGS

    rows = DDGS().text(query, max_results=n, backend=backend) or []
    return [
        SearchResult(r.get("title", ""), r.get("href", ""), r.get("body", ""))
        for r in rows
        if is_web_url(r.get("href", ""))
    ][:n]


async def _brave(query: str, n: int, client: httpx.AsyncClient) -> list[SearchResult]:
    r = await client.get(
        "https://api.search.brave.com/res/v1/web/search",
        params={"q": query, "count": min(n, 20)},
        headers={
            "X-Subscription-Token": _env("BRAVE_API_KEY", "Brave"),
            "Accept": "application/json",
        },
    )
    r.raise_for_status()
    items = r.json().get("web", {}).get("results", [])
    return [SearchResult(i.get("title", ""), i["url"], i.get("description", "")) for i in items][:n]


async def _searxng(query: str, n: int, client: httpx.AsyncClient) -> list[SearchResult]:
    base = _env("SEARXNG_URL", "SearXNG").rstrip("/")
    r = await client.get(f"{base}/search", params={"q": query, "format": "json"})
    r.raise_for_status()
    items = r.json().get("results", [])
    return [SearchResult(i.get("title", ""), i["url"], i.get("content", "")) for i in items][:n]


async def _google(query: str, n: int, client: httpx.AsyncClient) -> list[SearchResult]:
    r = await client.get(
        "https://www.googleapis.com/customsearch/v1",
        params={
            "key": _env("GOOGLE_API_KEY", "Google"),
            "cx": _env("GOOGLE_CSE_ID", "Google"),
            "q": query,
            "num": min(n, 10),
        },
    )
    r.raise_for_status()
    items = r.json().get("items", [])
    return [SearchResult(i.get("title", ""), i["link"], i.get("snippet", "")) for i in items][:n]


async def fetch_page(url: str, client: httpx.AsyncClient) -> Document | None:
    """Download a page and extract its main text. Returns None on any failure."""
    try:
        r = await client.get(url, follow_redirects=True)
        r.raise_for_status()
        if "html" not in r.headers.get("content-type", "html"):
            return None
        html = r.text
        text = await asyncio.to_thread(html_to_text, html, str(r.url))
    except Exception as e:  # network errors, bad encodings, parser failures
        logger.info("fetch failed for %s: %s", url, e)
        return None
    if not text:
        return None
    return Document(text, {"source": str(r.url), "title": html_title(html)})


def make_client(timeout: float) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=timeout, headers={"User-Agent": USER_AGENT}, follow_redirects=True
    )
