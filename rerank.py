"""Module 8 — Thursday Stretch (Honors Track): Cross-Encoder Re-Ranking.

Add a cross-encoder re-ranking stage to the lab's hybrid retriever and
evaluate the cost/benefit. Cross-encoders score (query, passage) pairs
jointly rather than independently — they produce a more discriminative
ranking, but at a real latency cost.

Use cross-encoder/ms-marco-MiniLM-L-6-v2 from sentence-transformers.
"""

from __future__ import annotations

import weaviate

from retrieval_helpers import hybrid_search
from typing import Any
from sentence_transformers import CrossEncoder
from retrieval_helpers import CLASS_NAME, hybrid_search


CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_CROSS_ENCODER: CrossEncoder | None = None

def get_cross_encoder() -> CrossEncoder:
    """Load the cross-encoder once and reuse it."""
    global _CROSS_ENCODER

    if _CROSS_ENCODER is None:
        _CROSS_ENCODER = CrossEncoder(CROSS_ENCODER_MODEL)

    return _CROSS_ENCODER

def cross_encoder_rerank(query: str, candidates: list[dict], k_out: int = 5) -> list[str]:
    """Re-rank a candidate list using a cross-encoder.

    `candidates` is a list of {"doc_id": str, "text": str} (or a similar
    schema providing the text to score). Score each (query, candidate.text)
    pair; sort descending; return the top-`k_out` doc_id strings.

    Hint:
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        pairs = [(query, c["text"]) for c in candidates]
        scores = ce.predict(pairs)
        # argsort descending, take top k_out, map back to doc_id
    """

    if not candidates:
        return []

    ce = get_cross_encoder()

    pairs = [(query, candidate["text"]) for candidate in candidates]
    scores = ce.predict(pairs)

    ranked = sorted(
        zip(candidates, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    return [candidate["doc_id"] for candidate, _score in ranked[:k_out]]

def fetch_candidates_by_doc_ids(
    client: weaviate.Client,
    doc_ids: list[str],
) -> list[dict[str, str]]:
    """Resolve doc_ids back to text fields from Weaviate."""
    if not doc_ids:
        return []

    operands = [
        {
            "path": ["doc_id"],
            "operator": "Equal",
            "valueText": doc_id,
        }
        for doc_id in doc_ids
    ]

    where_filter = {
        "operator": "Or",
        "operands": operands,
    }

    result = (
        client.query
        .get(CLASS_NAME, ["doc_id", "title", "question_text", "answer_text", "text"])
        .with_where(where_filter)
        .with_limit(len(doc_ids))
        .do()
    )

    items = result.get("data", {}).get("Get", {}).get(CLASS_NAME, []) or []

    by_doc_id: dict[str, dict[str, str]] = {}

    for item in items:
        doc_id = item["doc_id"]
        passage = item.get("text", "")
        if not passage:

           passage = " ".join(
              part
              for part in [
                  item.get("title", ""),
                  item.get("question_text", ""),
                  item.get("answer_text", ""),
                
            ]
            if part
        )

        by_doc_id[doc_id] = {
            "doc_id": doc_id,
            "text": passage,
        }

    candidates = []
    for doc_id in doc_ids:
        if doc_id in by_doc_id:
            candidates.append(by_doc_id[doc_id])
        else:
            candidates.append({"doc_id": doc_id, "text": doc_id})

    return candidates

    


def rerank_search(
    client: weaviate.Client,
    query: str,
    embedder,
    k_in: int = 50,
    k_out: int = 5,
) -> list[str]:
    """Two-stage retriever: hybrid retrieve k_in, cross-encoder re-rank to k_out.

    Stage 1: hybrid_search(client, query, k_in, embedder, alpha=0.5) -> list[doc_id]
    Stage 2: resolve each doc_id back to its text from Weaviate
    Stage 3: cross_encoder_rerank(query, candidates, k_out)

    Return the ordered list of doc_id strings, length <= k_out.
    """
    candidate_doc_ids = hybrid_search(
        client=client,
        query=query,
        k=k_in,
        embedder=embedder,
        alpha=0.5,
    )

    candidates = fetch_candidates_by_doc_ids(client, candidate_doc_ids)

    return cross_encoder_rerank(query, candidates, k_out=k_out)
