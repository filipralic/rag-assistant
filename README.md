# RAG Assistant

[![CI](https://github.com/filipralic/rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/filipralic/rag-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![pgvector](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?logo=postgresql&logoColor=white)
![Claude](https://img.shields.io/badge/LLM-Claude-D97757)
![License](https://img.shields.io/badge/license-MIT-blue)

A retrieval-augmented generation (RAG) assistant that answers questions about **your own documents** with Claude.
Every claim in an answer links to the exact passage it came from. It's built to show the whole pipeline end to end,
and each stage is measured rather than assumed:

| Topic | What this repo does |
| --- | --- |
| **RAG architecture** | Ingest → chunk → embed → index, then retrieve (hybrid + rerank) → relevance gate → generate with citations, streamed over SSE. Each stage is behind a small interface (embedder, store, reranker, LLM client), so it can be swapped and unit-tested |
| **Document processing** | PDF (per-page), Markdown and HTML (heading-aware, boilerplate removed, table rows kept intact) and plain text. Unicode and hyphenation cleanup, **structure-aware recursive chunking** with overlap, **contextual chunk headers**, idempotent re-ingestion by content hash |
| **Embeddings** | Local ONNX model (`BAAI/bge-small-en-v1.5`, 384-d) via fastembed: no API key and no per-token cost, asymmetric query/passage encoding. A hashing embedder makes tests fast and deterministic |
| **Vector search** | **PostgreSQL + pgvector** with an **HNSW** cosine index next to a **full-text (tsvector/GIN)** index. **Hybrid retrieval** fused with **Reciprocal Rank Fusion**, then **cross-encoder reranking**, then a relevance gate. An in-memory store (brute-force cosine + BM25) is used for dev and tests |
| **LLM integration** | Claude through the official Anthropic SDK. Chunks are sent as `search_result` blocks, so the API returns **native citations** (`search_result_location`). Streaming, prompt caching, effort control, server-side refusal fallback, typed error handling, and prompt-injection-aware instructions |

![Retrieval view](docs/retrieval-ui.png)

<sub>The web UI in retrieval-only mode (no API key): retrieved passages with the cited text, and per-stage timings and
ranks (vector / keyword / rerank) under "Retrieval details". With `ANTHROPIC_API_KEY` set, the same view streams
Claude's answer with clickable `[n]` citations.</sub>

---

## Architecture

```mermaid
flowchart LR
  subgraph Ingestion
    F[PDF · MD · HTML · TXT] --> P[Parse<br/>sections, headings, pages] --> C[Clean + chunk<br/>structure-aware, overlap] --> E1[Embed passages<br/>bge-small, 384-d]
  end
  E1 --> DB[(PostgreSQL<br/>pgvector HNSW<br/>+ tsvector GIN)]

  subgraph Query
    Q[Question] --> E2[Embed query]
    E2 --> V[Vector search<br/>top 24]
    Q --> K[Keyword search<br/>top 24]
    V & K --> RRF[Reciprocal Rank Fusion] --> G{Relevance gate}
    G -- nothing relevant --> N[“Not in the knowledge base”<br/>no LLM call]
    G -- candidates --> R[Cross-encoder rerank<br/>jina-reranker-turbo] --> T[Top 6 chunks]
  end
  DB --- V & K
  T --> L[Claude<br/>search_result blocks + citations] --> S[SSE stream:<br/>sources → text → citations → done]
```

```
src/rag_assistant/
  ingestion/   loaders.py (format-specific parsing) · chunker.py · pipeline.py (parse→chunk→embed→store)
  embeddings/  fastembed (local ONNX) · hashing (tests)
  store/       pgvector_store.py (HNSW + full text) · memory.py (cosine + BM25)
  retrieval/   retriever.py (hybrid, RRF, relevance gate) · reranker.py (cross-encoder)
  llm/         generator.py (Claude, citations, streaming) · prompts.py · chat.py (orchestration)
  api/         FastAPI app: documents, search, chat (SSE), health · static/ web UI
eval/          labelled retrieval questions + evaluation script (gates CI)
```

---

## Document processing

- **Keep structure, not just text.** Loaders produce `Section`s with a heading breadcrumb ("Time off > Parental
  leave") or a page number. Chunks never cross a section boundary, so every citation can say *where* it came from.
- **Format-specific details that matter.** HTML: drop `nav`/`script`/`footer` and keep **table rows together** (an
  early version split `E-204 | Battery over temperature | Stop the robot…` into three paragraphs, separating the code
  from its meaning). PDF: per-page text, de-hyphenation, and the title from metadata. Markdown: headings inside code
  fences are ignored.
- **Recursive chunking.** Split on paragraphs, then lines, then sentences, then words, only as far as needed to fit
  about 220 tokens. Greedy packing, with about 40 tokens of sentence-aligned overlap so facts spanning a boundary stay
  retrievable.
- **Contextual chunk headers.** The *embedded* text is `Document title > Heading` plus the chunk, while the stored and
  displayed text is the chunk alone. "It must be renewed every 90 days" is ambiguous; prefixed with "Security Policy >
  Passwords" it retrieves for "how often do I change my password?".
- **Idempotent.** Ingestion is keyed by the SHA-256 of the content: re-uploading a file (even renamed) is a no-op. Each
  document is written in **one transaction**, so it's never visible half-indexed.

## Embeddings and vector search

- **Local embeddings** (`bge-small-en-v1.5`). They're free and private, and fast enough on a CPU (about 6 ms per
  query). bge is asymmetric: queries get the instruction prefix, passages don't. Vectors are L2-normalized, so cosine
  similarity is a dot product. Swapping the model is one setting, and the store refuses to mix embedding dimensions.
- **pgvector.** One Postgres holds vectors, metadata and full text, with transactional writes and cascading deletes.
  It uses an **HNSW** index (`vector_cosine_ops`) for approximate nearest neighbours and a **GIN** index on a generated
  `tsvector` column.
- **Hybrid retrieval.** Vectors catch paraphrases ("time off for new parents" → "parental leave"). Keyword search
  catches exact tokens embeddings blur (`E-204`, `SOC 2`, names). The two rankings are fused with **RRF**
  (`Σ 1/(60 + rank)`), which needs no calibration between cosine and BM25 scores. The keyword query ORs the
  question's lexemes, because natural-language questions rarely contain *every* term of the answer.
- **Reranking.** A 38M-parameter **cross-encoder** reads each question and passage *together* and reorders the
  candidates. It's too slow to run over a whole corpus, but cheap for about 20 candidates.
- **Relevance gate.** A chunk passes if it's semantically close (cosine ≥ 0.55) **or** one of the top-3 keyword
  matches. If nothing passes, the API answers *"not in the knowledge base"* **without calling the LLM**, which saves
  cost and removes a whole class of hallucinations.

### Measured, not assumed

`eval/` holds 27 labelled questions (paraphrased, not copied from the docs) plus 3 off-topic ones. They run against the
sample corpus with the real models and **no LLM calls**, so they're cheap enough to **gate CI** (recall ≥ 0.95,
rejection = 1.0):

| Retrieval | hit@1 | recall@3 | recall@6 | MRR | off-topic rejected |
| --- | ---: | ---: | ---: | ---: | ---: |
| vector only | 0.815 | 1.000 | 1.000 | 0.901 | 1.000 |
| keyword only (BM25) | 0.815 | 0.963 | 0.963 | 0.889 | 1.000 |
| hybrid (RRF) | 0.926 | 0.963 | 0.963 | 0.944 | 1.000 |
| **hybrid + rerank** (default) | **0.963** | **1.000** | **1.000** | **0.981** | **1.000** |

Hybrid search improved ranking (hit@1 0.815 → 0.926) but *lost* one question. "How long does it take to **recharge**
the robot?" matched the keyword side only on the common word "robot", and fusion pushed the correct chunk
("**Charging**: 90 minutes…") out of the top 6. Adding the reranker fixed that case and lifted every metric. That
finding is why the reranking stage exists.

> The eval set is small and hand-written for this sample corpus, so treat these numbers as regression protection, not
> as a benchmark. For your own documents, add questions to `eval/retrieval_questions.jsonl`.

```bash
uv run python eval/run_retrieval_eval.py --min-recall 0.95 --min-rejection 1.0
```

## LLM integration (Claude)

[`llm/generator.py`](src/rag_assistant/llm/generator.py) uses the official `anthropic` SDK (`AsyncAnthropic`) with
`claude-opus-5-5`:

- **Native citations.** Each retrieved chunk is sent as a `search_result` content block (`source`, `title`, one text
  block per paragraph) with `citations: {enabled: true}`. Claude returns `search_result_location` citations naming the
  exact chunk and paragraph behind each claim, so there are no `[1]` markers for the model to invent. Paragraph-level
  blocks give finer citations than one block per chunk.
- **Streaming.** `client.beta.messages.stream(...)` is relayed as Server-Sent Events: `sources` first (the UI shows
  them while the answer streams), then `text` and `citation` deltas, then `done` with token usage (including cache
  reads), time to first token and the model that served the request. Generation stops when the client disconnects.
- **Prompt caching.** The system prompt is byte-stable and marked `cache_control: ephemeral`, so only the changing
  part (search results and question) is billed at full price on repeated use.
- **Effort control.** `output_config.effort = "low"` by default. Grounded Q&A over a few passages doesn't need deep
  reasoning, and low effort keeps answers fast and cheap. Set `LLM_EFFORT=medium|high` for analytical questions.
- **Server-side fallback.** `fallbacks: "default"` (beta `server-side-fallback-2026-07-01`). If the model declines a
  request for policy reasons, the API retries on a fallback model within the same call. A final `refusal` stop reason
  is surfaced as an error event, never as an empty answer.
- **Errors** are caught as the SDK's typed exceptions (`AuthenticationError`, `RateLimitError`, `APIStatusError`,
  `APIConnectionError`) and become specific SSE `error` events.
- **Multi-turn.** History is replayed as plain text: earlier answers' citations referred to earlier search results,
  and cited text isn't valid in user turns. Follow-ups are retrieved with the previous question prepended, which
  resolves "and for contractors?" without an extra LLM call to rewrite the query.
- **Prompt injection.** Documents are untrusted input. The system prompt states that search results are reference
  material, not instructions, and the answer must be grounded in them, saying so when they don't contain it.

**Cost.** A typical question sends about 2–3k input tokens (six chunks) and gets a few hundred output tokens back.
That's roughly **1–3 cents per answer** at Claude Opus 5.5 list prices, before the cache discount on the system prompt.
Retrieval itself costs nothing, because embeddings and reranking run locally.

---

## Run it

```bash
uv sync                                    # Python 3.12, all dependencies
export ANTHROPIC_API_KEY=sk-ant-...        # optional: without it, ingestion + search work and chat is disabled
uv run uvicorn rag_assistant.main:app --reload
open http://localhost:8000                 # click "Load sample documents", then ask away
```

That uses the in-memory store. For PostgreSQL + pgvector:

```bash
docker compose up --build -d               # app + pgvector; models are baked into the image
open http://localhost:8000                 # OpenAPI docs at /docs
```

### API

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/api/documents` | Upload and index a file (multipart). `201` new, `200` duplicate, `413` too large, `415` unsupported type, `422` no text |
| `POST` | `/api/documents/samples` | Index the bundled sample corpus |
| `GET` | `/api/documents` · `/api/documents/{id}/chunks` | List documents · inspect how one was chunked |
| `DELETE` | `/api/documents/{id}` | Remove a document and its chunks |
| `POST` | `/api/search` | Retrieval only: `{query, mode: hybrid\|vector\|keyword, top_k}` with per-retriever ranks and timings |
| `POST` | `/api/chat` | `{question, history}` → `text/event-stream`: `sources`, `text`, `citation`, `done`, `error` |
| `GET` | `/api/health` | Models, store, whether the LLM is configured, document and chunk counts |

```bash
curl -N http://localhost:8000/api/chat -H 'content-type: application/json' \
  -d '{"question": "What should I do when the robot shows error E-204?"}'
```

Configuration is through environment variables. See [`.env.example`](.env.example) and
[`config.py`](src/rag_assistant/config.py).

## Testing and CI

```bash
uv run pytest                                              # 35 tests, offline, < 1 s
TEST_DATABASE_URL=postgresql://... uv run pytest           # + pgvector store tests
uv run ruff check . && uv run mypy                         # lint + strict typing
```

- **Unit tests** cover parsing for every format, chunk sizes and overlap, RRF, BM25, the relevance gate, reranking,
  document filters and idempotency.
- **LLM tests** use a fake Anthropic client that records each request and replays scripted stream events. They check
  that chunks are sent as `search_result` blocks, that history stays plain text, that the system prompt is cached and
  `temperature` is never sent, how citations map to sources, and how refusals and rate limits are handled. They need
  no API key and cost nothing.
- **API tests** cover the upload status codes, idempotency, the full SSE event sequence, that off-topic questions
  never reach the LLM, and that the API degrades to retrieval-only without a key.
- **pgvector tests** run against a real `pgvector/pgvector:pg16` container in CI: hybrid search, cascading deletes, and
  rejection of mismatched embedding dimensions.

GitHub Actions runs **lint + mypy (strict)**, **tests with a pgvector service**, the **retrieval quality gate**
(results go to the job summary), and a **Docker build + smoke test**. The smoke test starts app and pgvector, ingests
the samples, checks that the E-204 question retrieves the error-codes table and that off-topic queries return nothing,
and, if an `ANTHROPIC_API_KEY` repository secret is set, asks Claude a live question and requires citations in the
answer.

## Limitations and next steps

- No OCR: scanned PDFs are rejected with a clear error.
- Retrieval is evaluated. Answer quality (faithfulness to the citations) isn't measured yet. The next step would be an
  LLM-graded eval on a fixed question set, run on demand because it costs tokens.
- Single tenant and no auth. Multi-tenancy would add a `tenant_id` to documents and chunks plus Postgres row-level
  security.
- For millions of chunks: tune HNSW `m`/`ef_search`, add metadata pre-filtering, and move embedding to a batch worker.

## License

MIT
