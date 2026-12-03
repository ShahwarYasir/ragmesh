"""Hybrid retrieval logic: RRF maths, BM25 ranking, and mode switching, all hermetic."""

import pytest
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from ragmesh import retrieval
from ragmesh.retrieval import reciprocal_rank_fusion, search_chunks, tokenize

DOCS = [
    Document(
        page_content="stdio cannot cross the Docker network boundary", metadata={"source": "a.md"}
    ),
    Document(
        page_content="SSE was superseded by streamable-http in 2025-03-26",
        metadata={"source": "b.md"},
    ),
    Document(page_content="FAISS stores local embeddings on disk", metadata={"source": "c.md"}),
    Document(page_content="jlowin fastmcp is a third-party wrapper", metadata={"source": "d.md"}),
]


@pytest.fixture(autouse=True)
def _fake_index(monkeypatch: pytest.MonkeyPatch) -> None:
    index = FAISS.from_documents(DOCS, DeterministicFakeEmbedding(size=16))
    monkeypatch.setattr(retrieval, "_load_index", lambda: index)
    retrieval._load_bm25.cache_clear()


def test_tokenize_lowercases_and_splits_on_punctuation() -> None:
    assert tokenize("Streamable-HTTP, 2025-03-26!") == ["streamable", "http", "2025", "03", "26"]


def test_rrf_scores_match_hand_calculation() -> None:
    # doc 1: rank 1 in list A and rank 2 in list B -> 1/61 + 1/62 (highest)
    # doc 2: rank 2 in A only -> 1/62 ; doc 3: rank 1 in B only -> 1/61
    fused = reciprocal_rank_fusion([[1, 2], [3, 1]])
    assert fused == [1, 3, 2]


def test_rrf_rewards_agreement_between_rankers() -> None:
    fused = reciprocal_rank_fusion([[5, 9, 7], [9, 5, 8]])
    assert set(fused[:2]) == {5, 9}


def test_bm25_mode_finds_exact_rare_term() -> None:
    results = search_chunks("jlowin", k=1, mode="bm25")
    assert results[0].metadata["source"] == "d.md"


def test_bm25_mode_returns_nothing_when_no_term_matches() -> None:
    assert search_chunks("zzzunknownzzz", k=3, mode="bm25") == []


def test_hybrid_surfaces_the_keyword_match() -> None:
    results = search_chunks("jlowin", k=2, mode="hybrid")
    assert "d.md" in {doc.metadata["source"] for doc in results}


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_every_mode_respects_k(mode: str) -> None:
    assert len(search_chunks("streamable http stdio", k=2, mode=mode)) <= 2  # type: ignore[arg-type]


def test_search_documents_uses_configured_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retrieval.settings, "retrieval_mode", "bm25")
    results = retrieval.search_documents("jlowin", k=1)
    assert results == [{"source": "d.md", "content": DOCS[3].page_content}]
