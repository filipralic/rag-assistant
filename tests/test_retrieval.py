from rag_assistant.embeddings.hashing import HashingEmbedder
from rag_assistant.ingestion.chunker import ChunkerConfig
from rag_assistant.ingestion.pipeline import IngestionPipeline
from rag_assistant.models import SearchHit
from rag_assistant.retrieval.retriever import Retriever, reciprocal_rank_fusion
from rag_assistant.store.memory import InMemoryStore, tokenize
from tests.fakes import FakeReranker

DOCS = {
    "leave.md": (
        b"# Leave\n## Parental leave\nNew parents receive 16 weeks of paid parental leave.\n"
        b"## Vacation\nEmployees get 25 vacation days."
    ),
    "robot.md": (
        b"# Robot\n## Errors\nError E-204 means the battery is overheating. Stop the robot.\n"
        b"## Charging\nCharging takes 90 minutes."
    ),
}


def build(reranker: FakeReranker | None = None) -> tuple[Retriever, InMemoryStore, IngestionPipeline]:
    embedder, store = HashingEmbedder(), InMemoryStore()
    pipeline = IngestionPipeline(embedder, store, ChunkerConfig(100, 10))
    for name, data in DOCS.items():
        pipeline.ingest(data, name)
    return Retriever(embedder, store, candidate_k=10, min_similarity=0.15, reranker=reranker), store, pipeline


def hit(cid: str) -> SearchHit:
    return SearchHit(cid, "d", "T", "f", "t", None, None, 0, 0.0)


def test_rrf_rewards_agreement_between_retrievers() -> None:
    fused = reciprocal_rank_fusion({"vector": [hit("a"), hit("b")], "keyword": [hit("b"), hit("c")]})
    assert [h.chunk_id for h in fused] == ["b", "a", "c"]
    assert fused[0].ranks == {"vector": 2, "keyword": 1}
    assert fused[0].score == round(1 / 62 + 1 / 61, 6)


def test_tokenizer_drops_stopwords_and_light_stems() -> None:
    assert tokenize("What are the robots doing?") == ["robot", "doing"]


def test_hybrid_retrieval_finds_the_right_section() -> None:
    retriever, _, _ = build()
    top = retriever.retrieve("how many weeks of parental leave", top_k=3).hits[0]
    assert top.heading == "Parental leave" and "16 weeks" in top.text
    assert top.ranks.keys() == {"vector", "keyword"}


def test_keyword_search_nails_exact_codes() -> None:
    retriever, _, _ = build()
    top = retriever.retrieve("E-204", top_k=3, mode="keyword").hits[0]
    assert "E-204" in top.text


def test_relevance_gate_returns_nothing_for_off_topic_questions() -> None:
    retriever, _, _ = build()
    assert retriever.retrieve("best banana bread recipe", top_k=5).hits == []


def test_document_filter_restricts_results() -> None:
    retriever, store, _ = build()
    robot = next(d for d in store.list_documents() if d.filename == "robot.md")
    hits = retriever.retrieve("weeks paid leave battery", top_k=5, document_ids=[robot.id]).hits
    assert hits and {h.filename for h in hits} == {"robot.md"}


def test_reranker_reorders_candidates_and_records_rank() -> None:
    retriever, _, _ = build(FakeReranker())
    plain = retriever.retrieve("battery charging robot", top_k=5, use_reranker=False).hits
    reranked = retriever.retrieve("battery charging robot", top_k=5).hits
    assert len(plain) > 1
    assert [h.chunk_id for h in reranked] == [h.chunk_id for h in reversed(plain)]
    assert reranked[0].ranks["rerank"] == 1


def test_ingestion_is_idempotent_and_delete_removes_from_search() -> None:
    retriever, store, pipeline = build()
    again = pipeline.ingest(DOCS["leave.md"], "copy-of-leave.md")
    assert again.duplicate and store.stats()["documents"] == 2
    store.delete_document(again.document.id)
    assert not any("16 weeks" in h.text for h in retriever.retrieve("parental leave weeks", 5).hits)
