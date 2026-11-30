from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class Section:
    """A structural unit extracted from a source file (a page of a PDF, a heading section of Markdown/HTML)."""

    text: str
    heading: str | None = None
    page: int | None = None


@dataclass(frozen=True)
class ParsedDocument:
    title: str
    sections: list[Section]


@dataclass(frozen=True)
class Chunk:
    document_id: str
    index: int
    text: str
    heading: str | None
    page: int | None
    id: str = ""

    def embedding_text(self, document_title: str) -> str:
        """Contextual chunk header: what gets embedded includes WHERE the text comes from.

        A chunk saying "It must be renewed every 90 days" is ambiguous on its own; prefixed with
        "Security Policy > Passwords" it retrieves for "how often do I change my password?".
        """
        context = " > ".join(p for p in (document_title, self.heading) if p)
        return f"{context}\n\n{self.text}" if context else self.text


@dataclass(frozen=True)
class DocumentInfo:
    id: str
    filename: str
    title: str
    content_type: str
    sha256: str
    num_chunks: int
    created_at: datetime


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    document_id: str
    document_title: str
    filename: str
    text: str
    heading: str | None
    page: int | None
    chunk_index: int
    score: float
    # Diagnostics: which retrievers found it and at what rank (1-based), for the /search debug view.
    ranks: dict[str, int] = field(default_factory=dict)
    similarity: float | None = None

    @property
    def location(self) -> str:
        parts = [self.heading or "", f"p. {self.page}" if self.page else ""]
        return " · ".join(p for p in parts if p)
