"""Documents, loaders and the text splitter."""

from __future__ import annotations

import csv
import hashlib
import logging
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Column names (case-insensitive) that hold the main text / URL / title in CSV & JSONL corpora.
TEXT_FIELDS = ("content", "text", "body", "page_content", "markdown")
SOURCE_FIELDS = ("url", "source", "href", "link")
TITLE_FIELDS = ("title", "name")


@dataclass
class Document:
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def source(self) -> str:
        return str(self.metadata.get("source", ""))

    @property
    def title(self) -> str:
        return str(self.metadata.get("title", ""))

    @property
    def id(self) -> str:
        """Stable id: the same chunk of the same source always gets the same id, so
        re-ingesting a corpus updates it in place instead of duplicating it."""
        h = hashlib.sha1()
        h.update(self.source.encode())
        h.update(b"\0")
        h.update(str(self.metadata.get("chunk", "")).encode())
        h.update(b"\0")
        h.update(self.text.encode())
        return h.hexdigest()


# --------------------------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------------------------

_SEPARATORS = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", "")


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Recursive character splitter: prefer paragraph, then line, sentence, word breaks.

    Every chunk is at most ``chunk_size`` characters; consecutive chunks share up to
    ``chunk_overlap`` characters of trailing context.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    text = text.strip()
    if not text:
        return []
    pieces = _atomize(text, chunk_size, _SEPARATORS)
    return _merge(pieces, chunk_size, chunk_overlap)


def _atomize(text: str, size: int, separators: tuple[str, ...]) -> list[str]:
    """Break text into pieces no longer than ``size``, each keeping its trailing separator."""
    if len(text) <= size:
        return [text]
    sep, rest = separators[0], separators[1:]
    if sep == "":
        return [text[i : i + size] for i in range(0, len(text), size)]
    if sep not in text:
        return _atomize(text, size, rest)
    parts = text.split(sep)
    out: list[str] = []
    for i, part in enumerate(parts):
        piece = part + (sep if i < len(parts) - 1 else "")
        if not piece:
            continue
        out.extend(_atomize(piece, size, rest) if len(piece) > size else [piece])
    return out


def _merge(pieces: list[str], size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for piece in pieces:
        if current and length + len(piece) > size:
            chunk = "".join(current).strip()
            if chunk:
                chunks.append(chunk)
            # Keep a tail of whole pieces as overlap, small enough to leave room for `piece`.
            while current and (length > overlap or length + len(piece) > size):
                length -= len(current[0])
                current.pop(0)
        current.append(piece)
        length += len(piece)
    chunk = "".join(current).strip()
    if chunk:
        chunks.append(chunk)
    return chunks


def split_documents(
    docs: Iterable[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    out: list[Document] = []
    for doc in docs:
        for i, chunk in enumerate(split_text(doc.text, chunk_size, chunk_overlap)):
            out.append(Document(chunk, {**doc.metadata, "chunk": i}))
    return out


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst"}
HTML_SUFFIXES = {".html", ".htm"}


def is_url(value: str) -> bool:
    return value.startswith(("http://", "https://"))


def load_path(path: str | Path) -> list[Document]:
    """Load a file, or every supported file under a directory."""
    p = Path(path)
    if p.is_dir():
        docs: list[Document] = []
        for child in sorted(p.rglob("*")):
            if child.is_file() and _supported(child):
                docs.extend(load_path(child))
        return docs
    if not p.exists():
        raise FileNotFoundError(p)
    suffix = p.suffix.lower()
    if suffix == ".csv":
        return list(_load_records(_read_csv(p), p))
    if suffix in {".jsonl", ".ndjson"}:
        return list(_load_records(_read_jsonl(p), p))
    if suffix == ".pdf":
        return _load_pdf(p)
    if suffix in HTML_SUFFIXES:
        text = html_to_text(p.read_text(errors="replace"))
        return [Document(text, {"source": str(p), "title": p.stem})] if text else []
    if suffix in TEXT_SUFFIXES:
        return [Document(p.read_text(errors="replace"), {"source": str(p), "title": p.stem})]
    raise ValueError(f"Unsupported file type: {p}")


def _supported(p: Path) -> bool:
    s = p.suffix.lower()
    return s in TEXT_SUFFIXES | HTML_SUFFIXES | {".csv", ".jsonl", ".ndjson", ".pdf"}


def _read_csv(p: Path) -> Iterator[dict[str, Any]]:
    csv.field_size_limit(1 << 30)  # crawled pages can be large
    with p.open(newline="", encoding="utf-8", errors="replace") as fh:
        yield from csv.DictReader(fh)


def _read_jsonl(p: Path) -> Iterator[dict[str, Any]]:
    import json

    with p.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _pick(row: dict[str, Any], names: tuple[str, ...]) -> tuple[str | None, Any]:
    lowered = {str(k).lower(): k for k in row}
    for name in names:
        if name in lowered:
            key = lowered[name]
            return key, row[key]
    return None, None


def _load_records(rows: Iterable[dict[str, Any]], origin: Path) -> Iterator[Document]:
    """One document per record. If a text-like column exists (content/text/body/...), it is
    the document text and the other columns become metadata; otherwise the whole record is
    rendered as ``key: value`` lines."""
    for i, row in enumerate(rows):
        text_key, text = _pick(row, TEXT_FIELDS)
        _, source = _pick(row, SOURCE_FIELDS)
        _, title = _pick(row, TITLE_FIELDS)
        meta: dict[str, Any] = {
            "source": str(source) if source else f"{origin}#row{i}",
            "title": str(title) if title else "",
        }
        if text_key is not None:
            body = str(text or "")
            extras = {k: v for k, v in row.items() if k != text_key and v not in (None, "")}
            # Short descriptive fields (title, description, ...) help retrieval: prepend them.
            header = [
                f"{k}: {v}"
                for k, v in extras.items()
                if str(k).lower() in {"title", "description", "summary", "keywords"}
            ]
            body = "\n".join([*header, body]) if header else body
        else:
            body = "\n".join(f"{k}: {v}" for k, v in row.items() if v not in (None, ""))
        if body.strip():
            yield Document(body, meta)


def _load_pdf(p: Path) -> list[Document]:
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise ImportError("PDF support needs: pip install 'devirag[pdf]'") from e
    reader = PdfReader(str(p))
    docs = []
    for n, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(Document(text, {"source": f"{p}#page={n}", "title": p.stem, "page": n}))
    return docs


# --------------------------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------------------------


def html_to_text(html: str, url: str | None = None) -> str:
    """Main-content extraction (boilerplate, nav and ads removed)."""
    import trafilatura

    text = trafilatura.extract(
        html, url=url, include_comments=False, include_tables=True, favor_recall=True
    )
    if text:
        return text.strip()
    # Fallback: crude tag strip for pages trafilatura can't parse.
    text = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def html_title(html: str) -> str:
    import html as _html

    m = re.search(r"(?is)<title[^>]*>(.*?)</title>", html)
    return _html.unescape(re.sub(r"\s+", " ", m.group(1))).strip() if m else ""
