import pytest

from rag_assistant.ingestion.loaders import (
    EmptyDocument,
    UnsupportedFileType,
    clean_text,
    parse_document,
)
from tests.pdfgen import make_pdf


def test_markdown_sections_keep_heading_breadcrumbs_and_ignore_code_fences() -> None:
    doc = parse_document(
        b"# Handbook\nIntro.\n## Time off\n### Vacation\n25 days.\n```\n# not a heading\n```\n## Pay\nMonthly.",
        "handbook.md",
    )
    assert doc.title == "Handbook"
    assert [(s.heading, s.text.splitlines()[0]) for s in doc.sections] == [
        (None, "Intro."),
        ("Time off > Vacation", "25 days."),
        ("Pay", "Monthly."),
    ]
    assert "# not a heading" in doc.sections[1].text


def test_html_drops_boilerplate_and_keeps_table_rows_together() -> None:
    html = b"""<html><head><title>Manual</title><script>track()</script></head><body>
      <nav>Home | Products</nav><h2>Errors</h2>
      <table><tr><td>E-1</td><td>Jam</td><td>Clear it</td></tr></table><footer>(c)</footer></body></html>"""
    doc = parse_document(html, "manual.html")
    assert doc.title == "Manual"
    assert doc.sections[0].heading == "Errors"
    assert doc.sections[0].text == "E-1 | Jam | Clear it"
    full = " ".join(s.text for s in doc.sections)
    assert "track()" not in full and "Home" not in full and "(c)" not in full


def test_pdf_pages_become_sections_with_page_numbers() -> None:
    pdf = make_pdf([["First page about passwords."], ["Second page about MFA."]], title="Security Policy")
    doc = parse_document(pdf, "policy.pdf")
    assert doc.title == "Security Policy"
    assert [(s.page, s.text) for s in doc.sections] == [
        (1, "First page about passwords."),
        (2, "Second page about MFA."),
    ]


def test_clean_text_fixes_hyphenation_and_whitespace() -> None:
    assert clean_text("authenti-\ncation   is\t\trequired\n\n\n\nNext") == "authentication is required\n\nNext"


def test_text_files_and_title_from_filename() -> None:
    doc = parse_document(b"Hello world", "customer_faq-v2.txt")
    assert doc.title == "Customer Faq V2"


def test_rejects_unsupported_and_empty_documents() -> None:
    with pytest.raises(UnsupportedFileType):
        parse_document(b"x", "image.png")
    with pytest.raises(EmptyDocument):
        parse_document(b"   \n ", "blank.txt")
    with pytest.raises(EmptyDocument):
        parse_document(make_pdf([[]]), "scanned.pdf")
