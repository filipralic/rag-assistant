from itertools import pairwise

import pytest

from rag_assistant.ingestion.chunker import ChunkerConfig, chunk_sections, estimate_tokens
from rag_assistant.models import Section

SENTENCE = "The quick brown fox jumps over the lazy dog near the river bank. "


def test_small_sections_become_one_chunk_each_and_never_merge() -> None:
    chunks = chunk_sections("d", [Section("Alpha.", "A"), Section("Beta.", "B", page=2)], ChunkerConfig(100, 10))
    assert [(c.text, c.heading, c.page, c.index) for c in chunks] == [("Alpha.", "A", None, 0), ("Beta.", "B", 2, 1)]


def test_long_sections_are_split_under_the_size_limit_with_overlap() -> None:
    text = "\n\n".join(SENTENCE * 3 for _ in range(12))
    chunks = chunk_sections("d", [Section(text, "Long")], ChunkerConfig(chunk_size=120, overlap=30))
    assert len(chunks) > 3
    assert all(estimate_tokens(c.text) <= 120 + 30 for c in chunks)
    # Each chunk starts with trailing context from the previous one.
    for prev, nxt in pairwise(chunks):
        assert nxt.text.split("\n\n")[0] in prev.text
    assert all(c.heading == "Long" for c in chunks)


def test_a_single_huge_paragraph_is_split_on_sentence_boundaries() -> None:
    chunks = chunk_sections("d", [Section(SENTENCE * 60)], ChunkerConfig(100, 0))
    assert len(chunks) >= 6
    assert all(c.text.rstrip().endswith(".") for c in chunks)


def test_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValueError):
        ChunkerConfig(chunk_size=50, overlap=50)


def test_embedding_text_adds_contextual_header() -> None:
    (chunk,) = chunk_sections("d", [Section("Renew every 90 days.", "Passwords")], ChunkerConfig())
    assert chunk.embedding_text("Security Policy") == "Security Policy > Passwords\n\nRenew every 90 days."
