"""Prompt construction.

Instructions go in the user turn rather than a system turn: reasoning models such as the
DeepSeek-R1 family are documented to work best without a system prompt, and some chat
templates don't support one at all. Every model gets the prompt through its own chat
template (no hand-written ``[INST]`` markup).
"""

from __future__ import annotations

from .llm import Message
from .store import ScoredDocument

INSTRUCTIONS = """\
Answer the question using the numbered sources below.
- Cite the sources you use inline, like [1] or [2][3].
- If the sources don't contain the answer, say so plainly; don't guess or use outside knowledge to fill gaps.
- Different sources may describe different people or things with the same name. Don't merge them.
- Be concise."""


def format_sources(hits: list[ScoredDocument], max_chars: int) -> tuple[str, list[ScoredDocument]]:
    """Render sources as a numbered list within a character budget. Returns the text and
    the hits actually included (so citations line up with what the model saw)."""
    blocks: list[str] = []
    used: list[ScoredDocument] = []
    remaining = max_chars
    for hit in hits:
        d = hit.doc
        header = f"[{len(used) + 1}] {d.title or 'Untitled'}"
        if d.source:
            header += f" ({d.source})"
        body = d.text.strip()
        room = remaining - len(header) - 2
        if room < 200:  # not worth including a sliver
            break
        if len(body) > room:
            body = body[:room].rsplit(" ", 1)[0] + " ..."
        block = f"{header}\n{body}"
        blocks.append(block)
        used.append(hit)
        remaining -= len(block) + 2
    return "\n\n".join(blocks), used


def build_messages(
    question: str, hits: list[ScoredDocument], max_chars: int
) -> tuple[list[Message], list[ScoredDocument]]:
    sources, used = format_sources(hits, max_chars)
    if not used:
        sources = "(no sources found)"
    # The question goes last so it can never be truncated away by a long context.
    content = f"{INSTRUCTIONS}\n\nSources:\n{sources}\n\nQuestion: {question}"
    return [{"role": "user", "content": content}], used
