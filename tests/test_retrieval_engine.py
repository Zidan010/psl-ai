"""
Tests — Retrieval Engine (FAISS + BM25 + MMR)
"""
import tempfile
import numpy as np
import pytest
from pathlib import Path

from src.retrieval.engine import (
    RetrievalEngine, TFIDFEmbedder, _BM25Scorer, _mmr_rerank, _load_embedder
)

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


# ── TFIDFEmbedder ─────────────────────────────────────────────────────────────

def test_tfidf_shape():
    emb = TFIDFEmbedder()
    vecs = emb.encode(["hello world", "legal document"])
    assert vecs.shape == (2, TFIDFEmbedder.DIM)


def test_tfidf_normalised():
    emb = TFIDFEmbedder()
    vecs = emb.encode(["liens and encumbrances"], normalize_embeddings=True)
    assert abs(float(np.linalg.norm(vecs[0])) - 1.0) < 1e-5


def test_tfidf_different_texts():
    emb = TFIDFEmbedder()
    vecs = emb.encode(["contract force majeure", "property title review"])
    sim = float(np.dot(vecs[0], vecs[1]))
    assert sim < 0.99   # different topics should differ


def test_load_embedder_fallback():
    embedder, backend, dim = _load_embedder("this-model-does-not-exist-xyz")
    assert backend == "tfidf"
    assert dim == TFIDFEmbedder.DIM
    assert isinstance(embedder, TFIDFEmbedder)


# ── BM25Scorer ────────────────────────────────────────────────────────────────

def test_bm25_higher_for_matching_doc():
    bm25 = _BM25Scorer()
    corpus = [
        "The mechanics lien filed by Allied Construction is outstanding.",
        "The weather in New York was pleasant this morning.",
    ]
    bm25.fit(corpus)
    score0 = bm25.score("mechanics lien outstanding", 0)
    score1 = bm25.score("mechanics lien outstanding", 1)
    assert score0 > score1


def test_bm25_zero_for_empty_corpus():
    bm25 = _BM25Scorer()
    assert bm25.score("anything", 0) == 0.0


def test_bm25_batch_scores():
    bm25 = _BM25Scorer()
    bm25.fit(["deed of trust bank", "force majeure clause", "privilege review memo"])
    scores = bm25.scores_for_query("deed trust", [0, 1, 2])
    assert len(scores) == 3
    assert scores[0] > scores[1]   # doc 0 matches better


# ── MMR reranker ──────────────────────────────────────────────────────────────

def test_mmr_selects_top_k():
    np.random.seed(42)
    vecs = np.random.rand(10, 8).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    query = np.random.rand(8).astype(np.float32)
    query /= np.linalg.norm(query)
    scores = np.random.rand(10).astype(np.float32)
    selected = _mmr_rerank(query, vecs, scores, top_k=4)
    assert len(selected) == 4
    assert len(set(selected)) == 4   # no duplicates


def test_mmr_diversity_reduces_redundancy():
    """MMR with low lambda should pick diverse docs, not just top-scoring ones."""
    dim = 16
    np.random.seed(0)
    query = np.ones(dim, dtype=np.float32)
    query /= np.linalg.norm(query)
    # 3 near-identical vecs (high relevance, low diversity)
    cluster = np.ones((3, dim), dtype=np.float32) + np.random.rand(3, dim) * 0.01
    cluster /= np.linalg.norm(cluster, axis=1, keepdims=True)
    # 2 different vecs
    diverse = np.random.rand(2, dim).astype(np.float32)
    diverse /= np.linalg.norm(diverse, axis=1, keepdims=True)
    vecs = np.vstack([cluster, diverse])
    scores = np.array([0.9, 0.89, 0.88, 0.5, 0.5], dtype=np.float32)

    # High diversity pressure → should include at least one diverse vec
    selected_diverse = _mmr_rerank(query, vecs, scores, top_k=3, lambda_mmr=0.2)
    # Pure relevance → should pick the top 3 from cluster
    selected_greedy = _mmr_rerank(query, vecs, scores, top_k=3, lambda_mmr=1.0)
    assert set(selected_greedy) == {0, 1, 2}
    assert set(selected_diverse) != {0, 1, 2}   # at least one diverse doc included


# ── RetrievalEngine integration ───────────────────────────────────────────────

@pytest.fixture
def engine(tmp_path):
    return RetrievalEngine(index_dir=str(tmp_path / "faiss"))


def _chunk(doc_id: str, idx: int, text: str) -> dict:
    return {"chunk_id": f"{doc_id}__chunk_{idx}", "document_id": doc_id,
            "filename": f"{doc_id}.pdf", "chunk_index": idx, "text": text}


def test_empty_returns_nothing(engine):
    assert engine.retrieve("any query") == []


def test_index_and_retrieve(engine):
    chunks = [
        _chunk("doc_a", 0, "The mechanics lien filed by Allied Construction for $87,500 is outstanding."),
        _chunk("doc_a", 1, "Title is vested in Meridian Holdings Inc., a Delaware corporation."),
        _chunk("doc_b", 0, "Force majeure clause requires five day written notice to the other party."),
    ]
    added = engine.index_chunks(chunks)
    assert added == 3

    results = engine.retrieve("mechanics lien outstanding amount", top_k=2)
    assert len(results) >= 1
    assert results[0].chunk_id == "doc_a__chunk_0"


def test_idempotent(engine):
    chunks = [_chunk("doc_x", 0, "Same chunk should not be indexed twice.")]
    assert engine.index_chunks(chunks) == 1
    assert engine.index_chunks(chunks) == 0


def test_bm25_score_in_result(engine):
    engine.index_chunks([_chunk("doc_c", 0, "Deed of trust in favor of First National Bank.")])
    results = engine.retrieve("deed trust bank", top_k=1)
    assert len(results) == 1
    assert results[0].bm25_score >= 0.0


def test_relevance_score_range(engine):
    engine.index_chunks([
        _chunk("doc_d", 0, "Outstanding lien on the property encumbrance."),
        _chunk("doc_d", 1, "Municipal assessment sidewalk repair unpaid."),
    ])
    for r in engine.retrieve("lien encumbrance", top_k=2):
        assert 0.0 <= r.relevance_score <= 1.0


def test_top_k_respected(engine):
    chunks = [_chunk("doc_e", i, f"Legal clause {i} content here in this document.") for i in range(10)]
    engine.index_chunks(chunks)
    results = engine.retrieve("legal clause", top_k=3)
    assert len(results) <= 3


def test_document_filter(engine):
    engine.index_chunks([
        _chunk("title_doc", 0, "Property title encumbrances and liens."),
        _chunk("case_doc",  0, "Case fact summary for Hartwell v Nexus."),
    ])
    results = engine.retrieve("title liens", top_k=5, document_ids=["title_doc"])
    assert all(r.document_id == "title_doc" for r in results)


def test_list_documents(engine):
    engine.index_chunks([
        _chunk("alpha", 0, "Alpha first chunk."),
        _chunk("alpha", 1, "Alpha second chunk."),
        _chunk("beta",  0, "Beta first chunk."),
    ])
    docs = engine.list_documents()
    ids = {d["document_id"] for d in docs}
    assert "alpha" in ids and "beta" in ids
    assert next(d for d in docs if d["document_id"] == "alpha")["chunk_count"] == 2


def test_collection_stats(engine):
    engine.index_chunks([_chunk("stat_doc", 0, "Stats test.")])
    stats = engine.collection_stats()
    assert stats["total_vectors"] == 1
    assert "BM25" in stats["index_type"]
    assert "MMR" in stats["index_type"]


def test_delete_document(engine):
    engine.index_chunks([
        _chunk("del_doc",  0, "To be deleted chunk one."),
        _chunk("del_doc",  1, "To be deleted chunk two."),
        _chunk("keep_doc", 0, "This document should be kept."),
    ])
    deleted = engine.delete_document("del_doc")
    assert deleted == 2
    docs = engine.list_documents()
    assert not any(d["document_id"] == "del_doc" for d in docs)


def test_persist_across_instances(tmp_path):
    idx_dir = str(tmp_path / "persist")
    e1 = RetrievalEngine(index_dir=idx_dir)
    e1.index_chunks([_chunk("persist_doc", 0, "Persistent index content.")])
    e2 = RetrievalEngine(index_dir=idx_dir)
    assert e2._index.ntotal == 1
    assert len(e2.retrieve("persistent")) == 1


@pytest.mark.skipif(not RAW_DIR.exists(), reason="Sample PDFs not generated")
def test_real_document(tmp_path):
    from src.document_processor import DocumentProcessor
    proc   = DocumentProcessor(output_dir=str(tmp_path / "processed"))
    engine = RetrievalEngine(index_dir=str(tmp_path / "faiss"))
    result = proc.process(RAW_DIR / "title_review_summary.pdf")
    added  = engine.index_document(result)
    assert added >= 1
    results = engine.retrieve("mechanics lien allied construction", top_k=3)
    assert len(results) >= 1
