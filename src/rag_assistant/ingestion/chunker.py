"""Structure-aware recursive chunking with overlap.

Strategy:
  1. Never merge text across sections (a chunk belongs to exactly one heading / page).
  2. Inside a section, split on the most meaningful boundary that gets pieces under the size
     limit: paragraphs, then lines, then sentences, then words.
  3. Greedily pack pieces into chunks of ~chunk_size tokens, carrying ~overlap tokens of trailing
     context into the next chunk so facts spanning a boundary remain retrievable.

Token counts are estimated (~0.75 words per token for English) - exact tokenizer counts aren't
needed to pick a chunk size, and this keeps ingestion dependency-free and fast.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from rag_assistant.models import Chunk, Section

_SEPARATORS = ["\n\n", "\n", r"(?<=[.!?])\s+", " "]


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text.split()) / 0.75))


@dataclass(frozen=True)
class ChunkerConfig:
    chunk_size: int = 220
    overlap: int = 40

    def __post_init__(self) -> None:
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")


def _split(text: str, max_tokens: int, separators: list[str]) -> list[str]:
    if estimate_tokens(text) <= max_tokens:
        return [text]
    if not separators:
        words = text.split()
        size = max(1, int(max_tokens * 0.75))
        return [" ".join(words[i : i + size]) for i in range(0, len(words), size)]
    sep, rest = separators[0], separators[1:]
    parts = [p for p in re.split(sep, text) if p.strip()]
    if len(parts) == 1:
        return _split(text, max_tokens, rest)
    out: list[str] = []
    for part in parts:
        out.extend(_split(part.strip(), max_tokens, rest))
    return out


def _tail(text: str, tokens: int) -> str:
    """The last ~`tokens` tokens of text, starting at a sentence boundary when possible."""
    if tokens <= 0:
        return ""
    words = text.split()
    tail = " ".join(words[-int(tokens * 0.75) :])
    sentence_start = re.search(r"(?<=[.!?])\s+([A-Z])", tail)
    return tail[sentence_start.start(1) :] if sentence_start else tail


def chunk_sections(document_id: str, sections: Iterable[Section], config: ChunkerConfig) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in sections:
        pieces = _split(section.text, config.chunk_size, _SEPARATORS)
        current: list[str] = []
        current_tokens = 0
        for piece in pieces:
            piece_tokens = estimate_tokens(piece)
            if current and current_tokens + piece_tokens > config.chunk_size:
                text = "\n\n".join(current)
                chunks.append(Chunk(document_id, len(chunks), text, section.heading, section.page))
                overlap = _tail(text, config.overlap)
                current = [overlap] if overlap else []
                current_tokens = estimate_tokens(overlap) if overlap else 0
            current.append(piece)
            current_tokens += piece_tokens
        if current:
            text = "\n\n".join(current)
            # Don't emit a chunk that is nothing but overlap from the previous one.
            if not chunks or text != _tail(chunks[-1].text, config.overlap) or len(current) > 1:
                chunks.append(Chunk(document_id, len(chunks), text, section.heading, section.page))
    return chunks
