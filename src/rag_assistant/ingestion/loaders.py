"""Turn uploaded files into structured text: sections with headings and page numbers.

Keeping structure (rather than one flat string) pays off twice: chunks never straddle two
unrelated sections, and every answer can cite "Security Policy > Passwords, p. 3".
"""

from __future__ import annotations

import io
import re
import unicodedata
from pathlib import PurePath

from bs4 import BeautifulSoup
from pypdf import PdfReader

from rag_assistant.models import ParsedDocument, Section

SUPPORTED_TYPES = {
    ".pdf": "application/pdf",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".html": "text/html",
    ".htm": "text/html",
    ".txt": "text/plain",
}


class UnsupportedFileType(ValueError):
    pass


class EmptyDocument(ValueError):
    pass


def content_type_for(filename: str) -> str:
    ext = PurePath(filename).suffix.lower()
    if ext not in SUPPORTED_TYPES:
        raise UnsupportedFileType(
            f"Unsupported file type {ext or '(none)'}; supported: {', '.join(sorted(SUPPORTED_TYPES))}"
        )
    return SUPPORTED_TYPES[ext]


def clean_text(text: str) -> str:
    """Normalize unicode, fix PDF hyphenation and whitespace while keeping paragraph breaks."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("­", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # "authenti-\ncation" -> "authentication"
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _title_from_filename(filename: str) -> str:
    stem = PurePath(filename).stem
    return re.sub(r"[-_]+", " ", stem).strip().title() or "Untitled"


def parse_pdf(data: bytes, filename: str) -> ParsedDocument:
    reader = PdfReader(io.BytesIO(data))
    sections = []
    for number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            sections.append(Section(text=text, page=number))
    meta_title = (reader.metadata.title if reader.metadata else None) or ""
    return ParsedDocument(title=meta_title.strip() or _title_from_filename(filename), sections=sections)


_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def parse_markdown(text: str, filename: str) -> ParsedDocument:
    """Split on headings and keep a breadcrumb ("Benefits > Parental leave") for each section."""
    title: str | None = None
    trail: list[tuple[int, str]] = []
    sections: list[Section] = []
    buffer: list[str] = []
    in_code = False

    def flush() -> None:
        body = clean_text("\n".join(buffer))
        if body:
            heading = " > ".join(h for _, h in trail) or None
            sections.append(Section(text=body, heading=heading))
        buffer.clear()

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else _MD_HEADING.match(line)
        if match:
            flush()
            level, heading = len(match.group(1)), match.group(2).strip()
            if level == 1 and title is None:
                title = heading
                trail = []
                continue
            trail = [(lvl, h) for lvl, h in trail if lvl < level] + [(level, heading)]
        else:
            buffer.append(line)
    flush()
    return ParsedDocument(title=title or _title_from_filename(filename), sections=sections)


def parse_html(text: str, filename: str) -> ParsedDocument:
    soup = BeautifulSoup(text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "svg", "form"]):
        tag.decompose()
    title = (soup.title.string.strip() if soup.title and soup.title.string else None) or (
        soup.h1.get_text(" ", strip=True) if soup.h1 else None
    )
    # Convert to markdown-ish text so the same heading-aware splitting applies.
    root = soup.body or soup
    lines: list[str] = []
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "tr", "dt", "dd", "blockquote"]):
        if el.name == "p" and el.find_parent(["li", "td", "blockquote"]):
            continue
        if el.name == "tr":
            # Keep a table row together ("E-204 | Battery over temperature | Stop the robot...") so
            # a code is never separated from its meaning when chunking or citing.
            cells = [c.get_text(" ", strip=True) for c in el.find_all(["td", "th"])]
            content = " | ".join(c for c in cells if c)
        else:
            content = el.get_text(" ", strip=True)
        if not content:
            continue
        if el.name in ("h1", "h2", "h3", "h4"):
            lines.append(f"{'#' * int(el.name[1])} {content}")
        elif el.name == "li":
            lines.append(f"- {content}")
        else:
            lines.append(content)
        lines.append("")
    parsed = parse_markdown("\n".join(lines), filename)
    return ParsedDocument(title=title or parsed.title, sections=parsed.sections)


def parse_text(text: str, filename: str) -> ParsedDocument:
    body = clean_text(text)
    return ParsedDocument(title=_title_from_filename(filename), sections=[Section(text=body)] if body else [])


def parse_document(data: bytes, filename: str) -> ParsedDocument:
    content_type = content_type_for(filename)
    if content_type == "application/pdf":
        parsed = parse_pdf(data, filename)
    else:
        text = data.decode("utf-8", errors="replace")
        parsed = {
            "text/markdown": parse_markdown,
            "text/html": parse_html,
            "text/plain": parse_text,
        }[content_type](text, filename)
    if not any(s.text for s in parsed.sections):
        raise EmptyDocument(f"No extractable text in {filename} (scanned PDFs need OCR first)")
    return parsed
