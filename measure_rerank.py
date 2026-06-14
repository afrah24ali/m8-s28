"""Measure hybrid baseline vs cross-encoder reranking."""

from __future__ import annotations

import json
import time

import weaviate
from sentence_transformers import SentenceTransformer

from rerank import cross_encoder_rerank, fetch_candidates_by_doc_ids
from retrieval_helpers import hybrid_search, index_corpus_if_needed


WEAVIATE_URL = "http://localhost:8080"
CORPUS_PATH = "data/corpus.jsonl"
EVAL_PATH = "data/retrieval_eval.jsonl"


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def get_query(row: dict) -> str:
    for key in ["query", "question", "question_text"]:
        if key in row:
            return row[key]
    raise KeyError(f"Could not find query field. Available keys: {list(row.keys())}")


def get_gold_id(row: dict) -> str:
    for key in [
        "doc_id",
        "gold_doc_id",
        "relevant_doc_id",
        "expected_doc_id",
        "target_doc_id",
        "answer_doc_id",
        "id",
    ]:
        if key in row:
            return row[key]
    raise KeyError(f"Could not find gold doc id field. Available keys: {list(row.keys())}")


def recall_at_5(predicted_ids: list[str], gold_id: str) -> float:
    return 1.0 if gold_id in predicted_ids[:5] else 0.0


def reciprocal_rank(predicted_ids: list[str], gold_id: str) -> float:
    for rank, doc_id in enumerate(predicted_ids, start=1):
        if doc_id == gold_id:
            return 1.0 / rank
    return 0.0


def average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0

        
def main() -> None:
    client = weaviate.Client(WEAVIATE_URL)
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    count = index_corpus_if_needed(client, CORPUS_PATH, embedder)
    print(f"Indexed corpus count: {count}")

    eval_rows = load_jsonl(EVAL_PATH)
    print(f"Evaluation rows: {len(eval_rows)}")

    hybrid_recalls = []
    hybrid_mrrs = []
    hybrid_latencies = []

    rerank_recalls = []
    rerank_mrrs = []
    rerank_hybrid_fetch_latencies = []
    rerank_ce_latencies = []
    rerank_total_latencies = []

    for row in eval_rows:
        query = get_query(row)
        gold_id = get_gold_id(row)

        # Baseline: hybrid top-5
        start = time.perf_counter()
        hybrid_ids = hybrid_search(
            client=client,
            query=query,
            k=5,
            embedder=embedder,
            alpha=0.5,
        )
        hybrid_ms = (time.perf_counter() - start) * 1000

        hybrid_recalls.append(recall_at_5(hybrid_ids, gold_id))
        hybrid_mrrs.append(reciprocal_rank(hybrid_ids, gold_id))
        hybrid_latencies.append(hybrid_ms)

        # Rerank pipeline: hybrid top-50 -> fetch text -> cross-encoder top-5
        total_start = time.perf_counter()

        hybrid_fetch_start = time.perf_counter()
        candidate_doc_ids = hybrid_search(
            client=client,
            query=query,
            k=50,
            embedder=embedder,
            alpha=0.5,
        )
        candidates = fetch_candidates_by_doc_ids(client, candidate_doc_ids)
        hybrid_fetch_ms = (time.perf_counter() - hybrid_fetch_start) * 1000

        ce_start = time.perf_counter()
        rerank_ids = cross_encoder_rerank(query, candidates, k_out=5)

                # Add after rerank_ids is created inside the loop
        hybrid_hit = gold_id in hybrid_ids[:5]
        rerank_hit = gold_id in rerank_ids[:5]

        if rerank_hit and not hybrid_hit:
            print("\nRERANK WIN")
            print("Query:", query)
            print("Gold:", gold_id)
            print("Hybrid:", hybrid_ids[:5])
            print("Rerank:", rerank_ids[:5])

        if hybrid_hit and not rerank_hit:
            print("\nRERANK LOSS")
            print("Query:", query)
            print("Gold:", gold_id)
            print("Hybrid:", hybrid_ids[:5])
            print("Rerank:", rerank_ids[:5])


        ce_ms = (time.perf_counter() - ce_start) * 1000

        total_ms = (time.perf_counter() - total_start) * 1000

        rerank_recalls.append(recall_at_5(rerank_ids, gold_id))
        rerank_mrrs.append(reciprocal_rank(rerank_ids, gold_id))
        rerank_hybrid_fetch_latencies.append(hybrid_fetch_ms)
        rerank_ce_latencies.append(ce_ms)
        rerank_total_latencies.append(total_ms)

    print()
    print("Hybrid baseline")
    print(f"Recall@5: {average(hybrid_recalls):.3f}")
    print(f"MRR: {average(hybrid_mrrs):.3f}")
    print(f"Latency ms/query: {average(hybrid_latencies):.1f}")

    print()
    print("Hybrid + Cross-Encoder Re-ranking")
    print(f"Recall@5: {average(rerank_recalls):.3f}")
    print(f"MRR: {average(rerank_mrrs):.3f}")
    print(f"Hybrid retrieval + fetch latency ms/query: {average(rerank_hybrid_fetch_latencies):.1f}")
    print(f"Cross-encoder latency ms/query: {average(rerank_ce_latencies):.1f}")
    print(f"Total latency ms/query: {average(rerank_total_latencies):.1f}")


if __name__ == "__main__":
    main()



    