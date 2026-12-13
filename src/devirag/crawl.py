"""A small, polite breadth-first crawler.

Respects robots.txt, stays on the seed domains by default, rate-limits per host, and writes
one JSON object per page (url, title, content, fetched_at) that ``devirag ingest`` reads.

Static HTML only: pages that render their content with JavaScript (React, Svelte, ...)
come back mostly empty -- see ROADMAP.md (v1.1, rendering service).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from .documents import Document, html_title, html_to_text
from .web import USER_AGENT

logger = logging.getLogger(__name__)

SKIP_SUFFIXES = (
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".svg",
    ".webp",
    ".ico",
    ".pdf",
    ".zip",
    ".gz",
    ".mp4",
    ".mp3",
    ".css",
    ".js",
    ".json",
    ".xml",
    ".woff",
    ".woff2",
    ".ttf",
    ".exe",
    ".dmg",
)


@dataclass
class CrawlConfig:
    max_pages: int = 50
    max_depth: int = 2
    same_domain: bool = True
    delay: float = 1.0  # seconds between requests to the same host
    timeout: float = 15.0
    concurrency: int = 4


class _LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)


def extract_links(html: str, base_url: str) -> list[str]:
    parser = _LinkParser()
    try:
        parser.feed(html)
    except Exception:
        return []
    out = []
    for href in parser.links:
        url, _ = urldefrag(urljoin(base_url, href.strip()))
        parts = urlsplit(url)
        if parts.scheme in ("http", "https") and not parts.path.lower().endswith(SKIP_SUFFIXES):
            out.append(url)
    return out


class Crawler:
    def __init__(
        self, config: CrawlConfig | None = None, transport: httpx.AsyncBaseTransport | None = None
    ):
        self.config = config or CrawlConfig()
        self._transport = transport  # for tests
        self._robots: dict[str, RobotFileParser | None] = {}
        self._last_hit: dict[str, float] = {}
        self._host_locks: dict[str, asyncio.Lock] = {}

    async def _allowed(self, client: httpx.AsyncClient, url: str) -> bool:
        parts = urlsplit(url)
        root = f"{parts.scheme}://{parts.netloc}"
        if root not in self._robots:
            rp: RobotFileParser | None = RobotFileParser()
            try:
                r = await client.get(f"{root}/robots.txt")
                if r.status_code >= 400:
                    rp = None  # no robots.txt: everything allowed
                else:
                    rp.parse(r.text.splitlines())
            except httpx.HTTPError:
                rp = None
            self._robots[root] = rp
        rp = self._robots[root]
        return rp is None or rp.can_fetch(USER_AGENT, url)

    async def _polite_get(self, client: httpx.AsyncClient, url: str) -> httpx.Response:
        host = urlsplit(url).netloc
        lock = self._host_locks.setdefault(host, asyncio.Lock())
        async with lock:
            wait = self._last_hit.get(host, 0) + self.config.delay - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            try:
                return await client.get(url)
            finally:
                self._last_hit[host] = time.monotonic()

    async def crawl(self, seeds: Iterable[str]) -> list[dict]:
        cfg = self.config
        seeds = [urldefrag(s)[0] for s in seeds]
        domains = {urlsplit(s).netloc for s in seeds}
        queue: deque[tuple[str, int]] = deque((s, 0) for s in seeds)
        seen: set[str] = set(seeds)
        pages: list[dict] = []
        sem = asyncio.Semaphore(cfg.concurrency)

        async with httpx.AsyncClient(
            timeout=cfg.timeout,
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
            transport=self._transport,
        ) as client:

            async def visit(url: str, depth: int) -> None:
                async with sem:
                    if not await self._allowed(client, url):
                        logger.info("robots.txt disallows %s", url)
                        return
                    try:
                        r = await self._polite_get(client, url)
                        r.raise_for_status()
                    except httpx.HTTPError as e:
                        logger.info("skip %s: %s", url, e)
                        return
                    if "html" not in r.headers.get("content-type", ""):
                        return
                    html = r.text
                text = await asyncio.to_thread(html_to_text, html, str(r.url))
                if text and len(pages) < cfg.max_pages:
                    pages.append(
                        {
                            "url": str(r.url),
                            "title": html_title(html),
                            "content": text,
                            "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        }
                    )
                if depth >= cfg.max_depth:
                    return
                for link in extract_links(html, str(r.url)):
                    if link in seen:
                        continue
                    if cfg.same_domain and urlsplit(link).netloc not in domains:
                        continue
                    seen.add(link)
                    queue.append((link, depth + 1))

            while queue and len(pages) < cfg.max_pages:
                batch = [queue.popleft() for _ in range(min(len(queue), cfg.concurrency))]
                await asyncio.gather(*(visit(u, d) for u, d in batch))
        return pages[: cfg.max_pages]


def write_jsonl(pages: list[dict], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as fh:
        for page in pages:
            fh.write(json.dumps(page, ensure_ascii=False) + "\n")


def fetch_documents(urls: list[str]) -> list[Document]:
    """Fetch exactly these pages (no link following)."""
    pages = asyncio.run(Crawler(CrawlConfig(max_pages=len(urls), max_depth=0)).crawl(urls))
    return [Document(p["content"], {"source": p["url"], "title": p["title"]}) for p in pages]
