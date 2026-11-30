import json

from fastapi.testclient import TestClient

from rag_assistant.api.app import create_app
from rag_assistant.config import Settings
from rag_assistant.embeddings.hashing import HashingEmbedder
from rag_assistant.store.memory import InMemoryStore
from tests.fakes import FakeAnthropic, cite, text
from tests.pdfgen import make_pdf

HANDBOOK = b"# Handbook\n## Parental leave\nThe primary caregiver receives 16 weeks of paid parental leave."


def sse(response_text: str) -> list[tuple[str, dict]]:
    events = []
    for block in response_text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def upload(client: TestClient, name: str, data: bytes) -> dict:
    res = client.post("/api/documents", files={"file": (name, data)})
    assert res.status_code in (200, 201), res.text
    return res.json()


def test_health_reports_configuration(client: TestClient) -> None:
    body = client.get("/api/health").json()
    assert body == {
        "status": "ok",
        "embedding_model": "hashing-256",
        "embedding_dimension": 256,
        "reranker_model": None,
        "vector_store": "InMemoryStore",
        "llm_model": "claude-opus-5-5",
        "llm_configured": True,
        "documents": 0,
        "chunks": 0,
    }


def test_upload_is_idempotent_and_documents_can_be_inspected_and_deleted(client: TestClient) -> None:
    first = client.post("/api/documents", files={"file": ("handbook.md", HANDBOOK)})
    assert first.status_code == 201
    doc = first.json()["document"]
    assert doc["title"] == "Handbook" and doc["num_chunks"] == 1
    assert set(first.json()["timings_ms"]) == {"parse", "chunk", "embed", "store"}

    again = client.post("/api/documents", files={"file": ("renamed.md", HANDBOOK)})
    assert again.status_code == 200 and again.json()["duplicate"] is True

    chunks = client.get(f"/api/documents/{doc['id']}/chunks").json()
    assert chunks[0]["heading"] == "Parental leave"
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 204
    assert client.get("/api/documents").json() == []
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 404


def test_upload_validation(client: TestClient, settings: Settings) -> None:
    assert client.post("/api/documents", files={"file": ("x.exe", b"MZ")}).status_code == 415
    assert client.post("/api/documents", files={"file": ("blank.txt", b"  ")}).status_code == 422
    big = b"a" * (settings.max_upload_mb * 1024 * 1024 + 1)
    assert client.post("/api/documents", files={"file": ("big.txt", big)}).status_code == 413


def test_pdf_upload_keeps_page_numbers(client: TestClient) -> None:
    upload(client, "policy.pdf", make_pdf([["Intro"], ["Passwords need 14 characters."]]))
    hits = client.post("/api/search", json={"query": "password characters", "mode": "keyword"}).json()["hits"]
    assert hits[0]["page"] == 2


def test_sample_corpus_loads(client: TestClient) -> None:
    loaded = client.post("/api/documents/samples").json()
    assert {d["document"]["filename"] for d in loaded} >= {"employee-handbook.md", "information-security-policy.pdf"}


def test_search_exposes_ranks_and_timings_per_mode(client: TestClient) -> None:
    upload(client, "handbook.md", HANDBOOK)
    body = client.post("/api/search", json={"query": "parental leave weeks", "mode": "hybrid"}).json()
    assert body["hits"][0]["ranks"].keys() == {"vector", "keyword"}
    assert {"embed_query", "vector_search", "keyword_search"} <= body["timings_ms"].keys()
    assert client.post("/api/search", json={"query": ""}).status_code == 422


def test_chat_streams_sources_then_cited_answer(client: TestClient, llm: FakeAnthropic) -> None:
    upload(client, "handbook.md", HANDBOOK)
    llm.script.events = [
        text("Primary caregivers get 16 weeks."),
        cite(0, "The primary caregiver receives 16 weeks..."),
    ]
    res = client.post(
        "/api/chat",
        json={
            "question": "How long is parental leave?",
            "history": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
        },
    )
    assert res.headers["content-type"].startswith("text/event-stream")
    events = sse(res.text)
    assert [e for e, _ in events] == ["sources", "text", "citation", "done"]
    assert events[0][1]["sources"][0]["heading"] == "Parental leave"
    assert events[2][1]["source"] == 1
    assert events[3][1]["usage"]["output_tokens"] == 80
    # The LLM saw the conversation history and the retrieved chunk as a search result.
    messages = llm.requests[0]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[-1]["content"][0]["type"] == "search_result"


def test_chat_without_relevant_context_does_not_call_the_llm(client: TestClient, llm: FakeAnthropic) -> None:
    upload(client, "handbook.md", HANDBOOK)
    events = sse(client.post("/api/chat", json={"question": "best banana bread recipe"}).text)
    assert [e for e, _ in events] == ["sources", "text", "done"]
    assert events[2][1]["stop_reason"] == "no_context"
    assert llm.requests == []


def test_chat_is_unavailable_without_an_api_key(settings: Settings) -> None:
    app = create_app(settings, embedder=HashingEmbedder(), store=InMemoryStore())
    with TestClient(app) as c:
        assert c.get("/api/health").json()["llm_configured"] is False
        res = c.post("/api/chat", json={"question": "anything"})
        assert res.status_code == 503 and "ANTHROPIC_API_KEY" in res.json()["detail"]
        assert c.post("/api/search", json={"query": "anything"}).status_code == 200  # retrieval still works


def test_ui_and_openapi_are_served(client: TestClient) -> None:
    assert "RAG Assistant" in client.get("/").text
    assert "/api/chat" in client.get("/openapi.json").json()["paths"]
