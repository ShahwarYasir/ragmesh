"""Load the pre-built FAISS index and search it, in vector, BM25 or hybrid mode.

Hybrid mode fuses the FAISS (semantic) ranking and the BM25 (keyword) ranking
with Reciprocal Rank Fusion (RRF). Used by the MCP tool.
"""

import re
from functools import lru_cache
from typing import Literal

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

from ragmesh.config import settings

Mode = Literal["vector", "bm25", "hybrid"]

_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Fuse several ranked lists of doc ids. Score = sum of 1 / (k + rank), rank from 1."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))


@lru_cache(maxsize=1)
def _load_index() -> FAISS:
    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    return FAISS.load_local(
        str(settings.faiss_index_dir), embeddings, allow_dangerous_deserialization=True
    )


def _all_chunks(index: FAISS) -> list[Document]:
    # The FAISS docstore already holds every chunk, so BM25 needs no extra file on disk.
    return list(index.docstore._dict.values())  # type: ignore[attr-defined]


@lru_cache(maxsize=1)
def _load_bm25() -> tuple[BM25Okapi, list[Document]]:
    chunks = _all_chunks(_load_index())
    return BM25Okapi([tokenize(chunk.page_content) for chunk in chunks]), chunks


def _bm25_ranking(query: str, pool: int) -> tuple[list[int], list[Document]]:
    bm25, chunks = _load_bm25()
    scores = bm25.get_scores(tokenize(query))
    ranked = sorted(range(len(chunks)), key=lambda i: -scores[i])
    # Drop zero-score chunks: BM25 has no signal for them, so they shouldn't earn RRF points.
    return [i for i in ranked[:pool] if scores[i] > 0], chunks


def _vector_ranking(query: str, pool: int, chunks: list[Document]) -> list[int]:
    index = _load_index()
    position = {chunk.page_content: i for i, chunk in enumerate(chunks)}
    hits = index.similarity_search(query, k=pool)
    return [position[hit.page_content] for hit in hits if hit.page_content in position]


def search_chunks(
    query: str, k: int = settings.retrieval_k, mode: Mode = "hybrid"
) -> list[Document]:
    if mode == "vector":
        return _load_index().similarity_search(query, k=k)

    pool = max(k * 4, 20)  # candidates pulled from each retriever before fusion
    bm25_rank, chunks = _bm25_ranking(query, pool)
    if mode == "bm25":
        return [chunks[i] for i in bm25_rank[:k]]

    fused = reciprocal_rank_fusion([_vector_ranking(query, pool, chunks), bm25_rank])
    return [chunks[i] for i in fused[:k]]


def search_documents(
    query: str, k: int = settings.retrieval_k, mode: Mode | None = None
) -> list[dict[str, str]]:
    results = search_chunks(query, k=k, mode=mode or settings.retrieval_mode)
    return [
        {"source": doc.metadata.get("source", "unknown"), "content": doc.page_content}
        for doc in results
    ]
