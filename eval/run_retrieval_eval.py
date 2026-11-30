"""Retrieval evaluation: does the right passage come back for a question?

Measures, for each search mode (vector / keyword / hybrid):
  - hit@1, recall@3, recall@k : is a chunk containing the expected answer ranked within the top N?
  - MRR                        : mean reciprocal rank of the first correct chunk
  - rejection                  : share of out-of-scope questions for which nothing passes the
                                 relevance gate (so the LLM is never called with irrelevant context)

Runs fully offline with the real embedding model and no LLM calls, so it is cheap enough to gate CI:

    uv run python eval/run_retrieval_eval.py --min-recall 0.9 --min-rejection 1.0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag_assistant.config import Settings
from rag_assistant.embeddings import create_embedder
from rag_assistant.ingestion.chunker import ChunkerConfig
from rag_assistant.ingestion.pipeline import IngestionPipeline
from rag_assistant.retrieval.reranker import CrossEncoderReranker
from rag_assistant.retrieval.retriever import Retriever
from rag_assistant.store.memory import InMemoryStore

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default=ROOT / "eval" / "retrieval_questions.jsonl", type=Path)
    parser.add_argument("--min-recall", type=float, default=0.0, help="fail if hybrid recall@k is below this")
    parser.add_argument("--min-rejection", type=float, default=0.0, help="fail if out-of-scope rejection is below this")
    parser.add_argument("--json", type=Path, help="write the metrics as JSON")
    args = parser.parse_args()

    settings = Settings()
    embedder = create_embedder(settings)
    store = InMemoryStore()
    pipeline = IngestionPipeline(
        embedder, store, ChunkerConfig(settings.chunk_size_tokens, settings.chunk_overlap_tokens)
    )
    for path in sorted((ROOT / "samples").iterdir()):
        pipeline.ingest(path.read_bytes(), path.name)
    reranker = None if settings.reranker_model == "none" else CrossEncoderReranker(settings.reranker_model)
    retriever = Retriever(embedder, store, settings.candidate_k, settings.min_similarity, reranker, settings.rerank_k)
    k = settings.top_k

    questions = [json.loads(line) for line in args.questions.read_text().splitlines() if line.strip()]
    in_scope = [q for q in questions if q["file"]]
    out_scope = [q for q in questions if not q["file"]]

    results: dict[str, dict[str, float]] = {}
    failures: list[str] = []
    # (label, search mode, rerank?) - the last row is what the application uses.
    configs = [("vector", "vector", False), ("keyword", "keyword", False), ("hybrid", "hybrid", False)]
    if reranker:
        configs.append(("hybrid+rerank", "hybrid", True))
    final = configs[-1][0]
    for label, mode, use_rerank in configs:
        ranks = []
        for q in in_scope:
            hits = retriever.retrieve(q["question"], k, mode, use_reranker=use_rerank).hits
            rank = next(
                (
                    i
                    for i, h in enumerate(hits, start=1)
                    if h.filename == q["file"] and q["contains"].lower() in h.text.lower()
                ),
                None,
            )
            ranks.append(rank)
            if label == final and (rank is None or rank > 3):
                failures.append(f"  rank {rank or '-':>2}  {q['question']}")
        n = len(ranks)
        rejected = sum(
            1 for q in out_scope if not retriever.retrieve(q["question"], k, mode, use_reranker=use_rerank).hits
        )
        results[label] = {
            "hit@1": sum(1 for r in ranks if r == 1) / n,
            "recall@3": sum(1 for r in ranks if r and r <= 3) / n,
            f"recall@{k}": sum(1 for r in ranks if r) / n,
            "mrr": sum(1 / r for r in ranks if r) / n,
            "rejection": rejected / len(out_scope) if out_scope else 1.0,
        }

    print(
        f"\nRetrieval eval: {len(in_scope)} questions + {len(out_scope)} out-of-scope, "
        f"{store.stats()['chunks']} chunks, embedder={embedder.name}\n"
    )
    cols = list(next(iter(results.values())))
    print(f"{'retrieval':<14} " + " ".join(f"{c:>10}" for c in cols))
    for label, metrics in results.items():
        print(f"{label:<14} " + " ".join(f"{metrics[c]:>10.3f}" for c in cols))
    if failures:
        print(f"\n{final} misses (answer not in top 3):\n" + "\n".join(failures))
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))

    best = results[final]
    ok = best[f"recall@{k}"] >= args.min_recall and best["rejection"] >= args.min_rejection
    print(
        f"\n{'PASS' if ok else 'FAIL'}: {final} recall@{k}={best[f'recall@{k}']:.3f} (min {args.min_recall}), "
        f"rejection={best['rejection']:.3f} (min {args.min_rejection})"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
