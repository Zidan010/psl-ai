"""
Retrieval Engine
================
Retrieves the most relevant document chunks for a query using a two-stage pipeline:

Stage 1 — Dense vector search (FAISS)
    Every chunk is embedded with sentence-transformers (all-MiniLM-L6-v2).
    A query is embedded the same way and cosine similarity is computed over
    all stored vectors. This catches semantic matches even when the exact
    words differ ("lien" matches "encumbrance", "counsel" matches "attorney").

Stage 2 — Hybrid reranking (BM25 + MMR)
    Raw FAISS results are reranked using two signals blended together:

    BM25 keyword score
        Measures how well the exact words in the query appear in the chunk.
        Complements semantic search: catches cases where the query uses the
        precise legal term that appears verbatim in the document.

    MMR (Maximal Marginal Relevance)
        Penalises chunks that are very similar to each other.
        Without this, FAISS often returns 5 nearly-identical chunks from
        the same paragraph. MMR ensures the top-K results are diverse and
        cover different aspects of the evidence.

    Final score = alpha * semantic_score
                + (1 - alpha) * bm25_score
                - diversity_penalty * redundancy_with_already_selected

How FAISS stores data
    FAISS only stores float32 vectors — it has no concept of text or metadata.
    A JSON sidecar file (metadata.json) maps the integer vector ID that FAISS
    returns back to the chunk text, document ID, filename, and chunk index.

Files on disk (data/faiss_index/)
    index.faiss    — FAISS binary vector index
    metadata.json  — {faiss_id: {chunk_id, document_id, filename, text, ...}}
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import faiss
import numpy as np

from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
#  EMBEDDING BACKENDS
# ══════════════════════════════════════════════════════════════════════════════

class TFIDFEmbedder:
    """
    Offline-safe fallback embedder used when sentence-transformers cannot
    be downloaded (restricted network / air-gapped environments).

    Produces 1024-dimensional vectors using TF-IDF term frequencies with
    hashed feature indices. Works entirely with stdlib + numpy.
    Quality is lower than sentence-transformers but still functional.
    """
    DIM = 1024

    def encode(
        self,
        texts: list[str],
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        vectors = np.array([self._vectorise(t) for t in texts], dtype=np.float32)
        if normalize_embeddings:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            vectors = vectors / norms
        return vectors

    def _vectorise(self, text: str) -> list[float]:
        tokens = re.findall(r"[a-z]+", text.lower())
        tf = Counter(tokens)
        total = max(sum(tf.values()), 1)
        vec = [0.0] * self.DIM
        for token, count in tf.items():
            idx = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.DIM
            vec[idx] += count / total
        return vec

    def get_sentence_embedding_dimension(self) -> int:
        return self.DIM


def _load_embedder(model_name: str):
    """
    Load sentence-transformers model. Falls back to TFIDFEmbedder if unavailable.
    Returns (embedder, backend_name, embedding_dim).
    """
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)
        dim = model.get_sentence_embedding_dimension()
        logger.info(f"Loaded sentence-transformers '{model_name}' (dim={dim})")
        return model, "sentence_transformers", dim
    except Exception as exc:
        logger.warning(
            f"sentence-transformers unavailable ({type(exc).__name__}). "
            "Using TF-IDF fallback — retrieval quality will be reduced. "
            "Install the model when network access is available."
        )
        emb = TFIDFEmbedder()
        return emb, "tfidf", TFIDFEmbedder.DIM


# ══════════════════════════════════════════════════════════════════════════════
#  BM25 KEYWORD SCORER
#  Scores chunks by exact keyword overlap with the query.
#  Complements semantic search — catches precise legal term matches.
# ══════════════════════════════════════════════════════════════════════════════

class _BM25Scorer:
    """
    BM25 (Best Match 25) ranking function.

    BM25 is the standard keyword-based relevance model used by search engines.
    It scores a document by:
      - How often the query terms appear in the document (term frequency)
      - How rare those terms are across all documents (inverse doc frequency)
      - Document length normalisation (long docs don't dominate just by size)

    Parameters:
      k1 = 1.5  controls term frequency saturation (diminishing returns)
      b  = 0.75 controls length normalisation strength
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._corpus_tokens: list[list[str]] = []
        self._df: Counter = Counter()      # document frequency per token
        self._avgdl: float = 0.0           # average document length

    def fit(self, texts: list[str]) -> None:
        """Build IDF statistics from a corpus of texts."""
        self._corpus_tokens = [self._tokenise(t) for t in texts]
        self._df = Counter()
        for tokens in self._corpus_tokens:
            for token in set(tokens):
                self._df[token] += 1
        total_len = sum(len(t) for t in self._corpus_tokens)
        self._avgdl = total_len / max(len(self._corpus_tokens), 1)

    def score(self, query: str, doc_index: int) -> float:
        """Return BM25 score for a single document given a query."""
        if not self._corpus_tokens or doc_index >= len(self._corpus_tokens):
            return 0.0
        query_tokens = self._tokenise(query)
        doc_tokens   = self._corpus_tokens[doc_index]
        doc_tf       = Counter(doc_tokens)
        dl           = len(doc_tokens)
        N            = len(self._corpus_tokens)
        score        = 0.0
        for term in query_tokens:
            if term not in doc_tf:
                continue
            df   = self._df.get(term, 0)
            idf  = math.log((N - df + 0.5) / (df + 0.5) + 1)
            tf   = doc_tf[term]
            norm = tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / max(self._avgdl, 1)))
            score += idf * norm
        return score

    def scores_for_query(self, query: str, doc_indices: list[int]) -> list[float]:
        """Return BM25 scores for a list of doc indices."""
        return [self.score(query, i) for i in doc_indices]

    @staticmethod
    def _tokenise(text: str) -> list[str]:
        return re.findall(r"[a-z]{2,}", text.lower())


# ══════════════════════════════════════════════════════════════════════════════
#  MMR RERANKER
#  Selects a diverse, non-redundant subset from FAISS candidates.
# ══════════════════════════════════════════════════════════════════════════════

def _mmr_rerank(
    query_vec: np.ndarray,
    candidate_vecs: np.ndarray,
    candidate_scores: np.ndarray,
    top_k: int,
    lambda_mmr: float = 0.6,
) -> list[int]:
    """
    Maximal Marginal Relevance selection.

    Without this, FAISS tends to return multiple nearly-identical chunks from
    the same paragraph (high relevance but zero diversity). MMR balances:
      - Relevance to the query
      - Dissimilarity to already-selected chunks

    At each step, selects the candidate that maximises:
        lambda * relevance_to_query - (1 - lambda) * max_similarity_to_selected

    lambda_mmr=1.0 → pure relevance (same as raw FAISS order)
    lambda_mmr=0.0 → pure diversity (ignores relevance)
    lambda_mmr=0.6 → default: relevance-weighted with diversity penalty

    Returns ordered list of indices into the candidate arrays.
    """
    if len(candidate_vecs) == 0:
        return []

    selected: list[int] = []
    remaining = list(range(len(candidate_vecs)))

    while remaining and len(selected) < top_k:
        if not selected:
            # First: pick highest relevance score
            best_idx = max(remaining, key=lambda i: candidate_scores[i])
        else:
            # Subsequent: balance relevance vs similarity to selected set
            selected_vecs = candidate_vecs[selected]                    # (S, dim)
            sim_to_selected = np.dot(candidate_vecs[remaining], selected_vecs.T)  # (R, S)
            max_sim = sim_to_selected.max(axis=1)                       # (R,)
            mmr_scores = (
                lambda_mmr * candidate_scores[remaining]
                - (1 - lambda_mmr) * max_sim
            )
            best_idx = remaining[int(np.argmax(mmr_scores))]

        selected.append(best_idx)
        remaining.remove(best_idx)

    return selected


# ══════════════════════════════════════════════════════════════════════════════
#  DATA MODELS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    text: str
    chunk_index: int
    distance: float          # raw FAISS inner-product score
    relevance_score: float   # final hybrid score, normalised 0–1
    bm25_score: float = 0.0  # keyword match component


# ══════════════════════════════════════════════════════════════════════════════
#  JSON METADATA STORE
# ══════════════════════════════════════════════════════════════════════════════

class _MetadataStore:
    """
    Maps FAISS integer IDs → chunk text and metadata.
    Stored as a JSON file alongside index.faiss.
    Keys are strings in JSON (JSON spec); converted to int at the boundary.
    """

    def __init__(self, path: Path):
        self._path = path
        self._data: dict[int, dict] = {}
        self._load()

    def _load(self):
        if self._path.exists():
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            self._data = {int(k): v for k, v in raw.items()}

    def _save(self):
        raw = {str(k): v for k, v in self._data.items()}
        self._path.write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")

    def next_id(self) -> int:
        return max(self._data.keys(), default=-1) + 1

    def known_chunk_ids(self) -> set[str]:
        return {v["chunk_id"] for v in self._data.values()}

    def add_batch(self, records: list[tuple[int, dict]]):
        for faiss_id, record in records:
            self._data[faiss_id] = record
        self._save()

    def get_batch(self, faiss_ids: list[int]) -> dict[int, dict]:
        return {fid: self._data[fid] for fid in faiss_ids if fid in self._data}

    def delete_by_document(self, document_id: str) -> list[int]:
        to_delete = [fid for fid, v in self._data.items() if v["document_id"] == document_id]
        for fid in to_delete:
            del self._data[fid]
        if to_delete:
            self._save()
        return to_delete

    def all_records(self) -> list[tuple[int, dict]]:
        return sorted(self._data.items())

    def documents_summary(self) -> list[dict]:
        counts: dict[str, dict] = {}
        for v in self._data.values():
            doc_id = v["document_id"]
            if doc_id not in counts:
                counts[doc_id] = {"document_id": doc_id, "filename": v["filename"], "chunk_count": 0}
            counts[doc_id]["chunk_count"] += 1
        return list(counts.values())

    def __len__(self) -> int:
        return len(self._data)


# ══════════════════════════════════════════════════════════════════════════════
#  RETRIEVAL ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class RetrievalEngine:
    """
    Two-stage retrieval: FAISS dense search → hybrid BM25+MMR reranking.

    Quick reference:
        engine = RetrievalEngine()
        engine.index_document(doc_result)       # after processing a PDF
        chunks = engine.retrieve("your query")  # returns ranked RetrievedChunk list
    """

    # How many extra candidates to fetch from FAISS before reranking.
    # Reranking only improves results if it has more candidates to choose from.
    FAISS_OVERFETCH = 4

    def __init__(
        self,
        index_dir: Optional[str] = None,
        embedding_model: Optional[str] = None,
    ):
        self._index_dir = Path(index_dir or settings.FAISS_INDEX_DIR)
        self._index_dir.mkdir(parents=True, exist_ok=True)

        self._index_path = self._index_dir / "index.faiss"
        self._meta_path  = self._index_dir / "metadata.json"

        self._embedder, self._backend, self._dim = _load_embedder(
            embedding_model or settings.EMBEDDING_MODEL
        )
        self._meta  = _MetadataStore(self._meta_path)
        self._index = self._load_or_create_index()
        self._bm25  = _BM25Scorer()
        self._rebuild_bm25()

        logger.info(
            f"RetrievalEngine ready | backend={self._backend} "
            f"dim={self._dim} | vectors={self._index.ntotal}"
        )

    # ── FAISS index persistence ───────────────────────────────────────────────

    def _load_or_create_index(self) -> faiss.Index:
        if self._index_path.exists():
            idx = faiss.read_index(str(self._index_path))
            logger.info(f"Loaded FAISS index ({idx.ntotal} vectors)")
            return idx
        idx = faiss.IndexIDMap(faiss.IndexFlatIP(self._dim))
        logger.info(f"Created new FAISS IndexFlatIP (dim={self._dim})")
        return idx

    def _save_index(self):
        faiss.write_index(self._index, str(self._index_path))

    # ── BM25 maintenance ─────────────────────────────────────────────────────

    def _rebuild_bm25(self):
        """Rebuild BM25 index from all stored chunk texts."""
        all_records = self._meta.all_records()
        if all_records:
            self._bm25.fit([r["text"] for _, r in all_records])
            self._faiss_id_to_bm25_idx = {fid: i for i, (fid, _) in enumerate(all_records)}
        else:
            self._faiss_id_to_bm25_idx = {}

    # ── Indexing ──────────────────────────────────────────────────────────────

    def index_document(self, doc_result) -> int:
        """Index all chunks from a DocumentResult. Skips already-indexed chunks."""
        new_chunks = [c for c in doc_result.chunks
                      if c["chunk_id"] not in self._meta.known_chunk_ids()]
        if not new_chunks:
            logger.info(f"All chunks already indexed for {doc_result.filename}")
            return 0
        return self._add_chunks(new_chunks)

    def index_chunks(self, chunks: list[dict]) -> int:
        """Index raw chunk dicts directly (for testing / scripted use)."""
        new_chunks = [c for c in chunks
                      if c["chunk_id"] not in self._meta.known_chunk_ids()]
        if not new_chunks:
            return 0
        return self._add_chunks(new_chunks)

    def _add_chunks(self, chunks: list[dict]) -> int:
        texts      = [c["text"] for c in chunks]
        embeddings = self._embed(texts)

        start_id  = self._meta.next_id()
        faiss_ids = np.arange(start_id, start_id + len(chunks), dtype=np.int64)

        self._index.add_with_ids(embeddings, faiss_ids)
        self._save_index()

        self._meta.add_batch([
            (int(faiss_ids[i]), {
                "chunk_id":    c["chunk_id"],
                "document_id": c["document_id"],
                "filename":    c["filename"],
                "chunk_index": c.get("chunk_index", i),
                "text":        c["text"],
            })
            for i, c in enumerate(chunks)
        ])

        self._rebuild_bm25()
        logger.info(f"Indexed {len(chunks)} new chunks | total={self._index.ntotal}")
        return len(chunks)

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        top_k: int = settings.TOP_K_RETRIEVAL,
        document_ids: Optional[list[str]] = None,
        semantic_weight: float = 0.7,
        mmr_lambda: float = 0.6,
    ) -> list[RetrievedChunk]:
        """
        Retrieve the most relevant, diverse chunks for a query.

        How it works:
          1. Embed the query and search FAISS for top candidates
             (fetches top_k × FAISS_OVERFETCH so reranking has room to work).
          2. Look up chunk text and metadata from the JSON sidecar.
          3. Score each candidate with BM25 (keyword overlap).
          4. Blend semantic score (from FAISS) + BM25 score.
          5. Run MMR to select a diverse top-K from the blended scores.

        Args:
            query:           Natural language question or instruction.
            top_k:           Number of chunks to return.
            document_ids:    Restrict results to specific document IDs (post-filter).
            semantic_weight: Weight of semantic score vs BM25 (0.0–1.0).
                             Higher = more semantic, lower = more keyword.
            mmr_lambda:      MMR diversity parameter (0.0–1.0).
                             Higher = more relevant, lower = more diverse.
        """
        if self._index.ntotal == 0:
            logger.warning("FAISS index is empty — index some documents first.")
            return []

        query_vec = self._embed([query])   # shape (1, dim)

        # Stage 1: FAISS — fetch more candidates than needed
        fetch_k = min(top_k * self.FAISS_OVERFETCH, self._index.ntotal)
        distances, faiss_ids = self._index.search(query_vec, fetch_k)
        distances = distances[0].tolist()
        faiss_ids = faiss_ids[0].tolist()

        valid_faiss_ids = [fid for fid in faiss_ids if fid >= 0]
        if not valid_faiss_ids:
            return []

        meta_by_id = self._meta.get_batch(valid_faiss_ids)

        # Filter by document_ids if requested
        candidates = []
        for fid, dist in zip(faiss_ids, distances):
            if fid < 0 or fid not in meta_by_id:
                continue
            row = meta_by_id[fid]
            if document_ids and row["document_id"] not in document_ids:
                continue
            candidates.append((fid, dist, row))

        if not candidates:
            return []

        # Stage 2: Hybrid scoring — semantic + BM25
        cand_faiss_ids  = [c[0] for c in candidates]
        cand_distances  = np.array([c[1] for c in candidates], dtype=np.float32)
        cand_rows       = [c[2] for c in candidates]

        # Semantic scores: inner-product ∈ [-1,1] → [0,1]
        semantic_scores = (cand_distances + 1.0) / 2.0

        # BM25 scores (normalised to [0,1])
        bm25_raw = np.array([
            self._bm25.score(query, self._faiss_id_to_bm25_idx.get(fid, 0))
            for fid in cand_faiss_ids
        ], dtype=np.float32)
        bm25_max = bm25_raw.max()
        bm25_scores = bm25_raw / bm25_max if bm25_max > 0 else bm25_raw

        # Blend
        hybrid_scores = (
            semantic_weight * semantic_scores
            + (1 - semantic_weight) * bm25_scores
        )

        # Stage 3: MMR — select diverse top-K
        cand_vecs = self._embed([r["text"] for r in cand_rows])
        selected_indices = _mmr_rerank(
            query_vec=query_vec[0],
            candidate_vecs=cand_vecs,
            candidate_scores=hybrid_scores,
            top_k=top_k,
            lambda_mmr=mmr_lambda,
        )

        results: list[RetrievedChunk] = []
        for idx in selected_indices:
            row  = cand_rows[idx]
            dist = float(cand_distances[idx])
            results.append(RetrievedChunk(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                filename=row["filename"],
                text=row["text"],
                chunk_index=row["chunk_index"],
                distance=round(dist, 4),
                relevance_score=round(float(hybrid_scores[idx]), 4),
                bm25_score=round(float(bm25_scores[idx]), 4),
            ))

        logger.info(
            f"Retrieved {len(results)} chunks for: '{query[:60]}' "
            f"[semantic={semantic_weight:.1f} bm25={1-semantic_weight:.1f} mmr_lambda={mmr_lambda}]"
        )
        return results

    # ── Inspection ────────────────────────────────────────────────────────────

    def list_documents(self) -> list[dict]:
        return self._meta.documents_summary()

    def collection_stats(self) -> dict:
        return {
            "total_vectors":     self._index.ntotal,
            "embedding_backend": self._backend,
            "embedding_dim":     self._dim,
            "index_type":        "FAISS IndexFlatIP + BM25 + MMR reranking",
            "index_path":        str(self._index_path),
            "metadata_path":     str(self._meta_path),
            "documents":         self.list_documents(),
        }

    def delete_document(self, document_id: str) -> int:
        """Remove all chunks for a document and rebuild the index."""
        removed_ids = self._meta.delete_by_document(document_id)
        if not removed_ids:
            return 0
        self._index = faiss.IndexIDMap(faiss.IndexFlatIP(self._dim))
        remaining = self._meta.all_records()
        if remaining:
            texts = [r["text"] for _, r in remaining]
            embeddings = self._embed(texts)
            ids = np.array([fid for fid, _ in remaining], dtype=np.int64)
            self._index.add_with_ids(embeddings, ids)
        self._save_index()
        self._rebuild_bm25()
        logger.info(f"Deleted {len(removed_ids)} chunks for '{document_id}'")
        return len(removed_ids)

    # ── Embedding helper ──────────────────────────────────────────────────────

    def _embed(self, texts: list[str]) -> np.ndarray:
        """Embed texts → L2-normalised float32 array (N, dim)."""
        vectors = self._embedder.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        ).astype(np.float32)
        faiss.normalize_L2(vectors)
        return vectors
