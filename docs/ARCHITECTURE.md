# Architecture Overview — PSL AI Document System

## High-Level Design

```
┌──────────────────────────────────────────────────────────────────────┐
│                   Pearson Specter Litt AI System                     │
│                                                                      │
│  ┌─────────────┐   ┌─────────────┐   ┌──────────────────────────┐   │
│  │  /documents │   │  /retrieve  │   │     /drafts/generate     │   │
│  │  (FastAPI)  │   │  (FastAPI)  │   │       (FastAPI)          │   │
│  └──────┬──────┘   └──────┬──────┘   └────────────┬─────────────┘   │
│         │                 │                        │                 │
│  ┌──────▼──────┐   ┌──────▼──────┐   ┌────────────▼─────────────┐   │
│  │  Document   │   │  Retrieval  │   │     Draft Generator      │   │
│  │  Processor  │──▶│   Engine    │──▶│    (Groq (Llama 3.3 70B))     │   │
│  └─────────────┘   └─────────────┘   └────────────┬─────────────┘   │
│         │                 │                        │                 │
│  ┌──────▼──────┐   ┌──────▼──────┐   ┌────────────▼─────────────┐   │
│  │ PyMuPDF +   │   │    FAISS    │   │    Improvement Loop      │   │
│  │ Tesseract   │   │ IndexFlatIP │   │  (SQLite + Claude API)   │   │
│  └─────────────┘   │  +          │   └──────────────────────────┘   │
│                    │  SQLite     │                                   │
│                    │  metadata   │                                   │
│                    └─────────────┘                                   │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Persistence Layout

```
data/
├── raw/                    ← input PDFs (uploaded or generated)
├── processed/              ← per-document JSON (text + metadata + chunks)
├── faiss_index/
│   ├── index.faiss         ← FAISS binary index (vectors only)
│   └── metadata.db         ← SQLite: chunk text + metadata keyed by faiss_id
└── edits.json + rules.json           ← SQLite: edits + style_rules + rule_usage tables
```

---

## Module Breakdown

### 1. Document Processor (`src/document_processor/processor.py`)

**Responsibility:** PDF → clean text → structured metadata → chunks.

```
PDF file
   │
   ├─ PyMuPDF direct text extraction  (primary, fast)
   │     └─ Page yields < 50 chars → OCR fallback via Tesseract
   │           └─ Page rendered at 2× zoom → Tesseract --oem 3 --psm 6
   │
   ├─ Text cleaning
   │     ├─ NFKD unicode normalisation
   │     ├─ Ligature replacement  (ﬁ→fi, ﬀ→ff …)
   │     ├─ Control character stripping  (\x00–\x1f except \n\t)
   │     └─ Consecutive blank-line collapsing
   │
   ├─ Confidence scoring  (printable-char ratio × text-density heuristic)
   │
   ├─ Structured metadata extraction  (regex)
   │     ├─ File / matter references
   │     ├─ Dollar amounts
   │     ├─ Dates
   │     ├─ Document type
   │     └─ Case numbers, parties
   │
   └─ Paragraph-aware chunking
         ├─ Split on \n\n boundaries first (preserves semantic units)
         ├─ Target size: 512 chars, overlap: 64 chars
         └─ Saved as JSON → data/processed/<doc_id>.json
```

**Key design choices:**
- OCR activates only on sparse pages — clean PDFs are never slowed by Tesseract.
- Processing results are persisted as human-inspectable JSON.
- Chunking is idempotent — re-processing the same file produces identical chunk IDs.

---

### 2. Retrieval Engine (`src/retrieval/engine.py`)

**Responsibility:** Embed chunks → FAISS index → semantic search → source attribution.

**Why FAISS?**
- Zero infrastructure: runs entirely in-process, no server required.
- `IndexFlatIP` (inner product on L2-normalised vectors) = exact cosine similarity.
- Binary index file is portable and fast to load.
- Scales to millions of vectors if needed.

**Two-store architecture:**

| Store | Contents | Why separate? |
|---|---|---|
| `index.faiss` | Float32 vectors only | FAISS is a pure numeric index — no text storage |
| `metadata.db` | chunk_id, document_id, filename, chunk_index, text | SQLite maps FAISS integer IDs back to content |

```
Indexing flow
   chunk text
      │
      ├─ Embed → L2-normalise → float32 (N × dim)
      ├─ FAISS: add_with_ids(vectors, sequential_int_ids)
      ├─ SQLite: INSERT (faiss_id, chunk_id, document_id, filename, text)
      └─ faiss.write_index() → data/faiss_index/index.faiss

Retrieval flow
   query string
      │
      ├─ Embed → L2-normalise → float32 (1 × dim)
      ├─ FAISS: search(query_vec, top_k) → (distances, faiss_ids)
      ├─ SQLite: SELECT ... WHERE faiss_id IN (...)
      ├─ Optional: post-filter by document_id list
      └─ Return RetrievedChunk list with relevance scores
```

**Embedding backend:**
- Primary: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, fast, high quality)
- Fallback: built-in `TFIDFEmbedder` (1024-dim hashed features, zero network, pure Python+numpy)
- The fallback activates automatically if the model cannot be downloaded — no configuration needed.

**Document deletion:**
- FAISS `IndexFlatIP` does not support selective deletion.
- We rebuild the index from remaining SQLite entries, which is correct and simple at this scale.

---

### 3. Draft Generator (`src/draft_generator/generator.py`)

**Responsibility:** Retrieved evidence + style rules → structured legal draft via Claude.

**Prompt architecture:**
```
System prompt
   ├─ Senior legal drafter persona
   ├─ Strict grounding rules:
   │     "Ground every claim in the EVIDENCE CHUNKS below."
   │     "If evidence is insufficient, write [INSUFFICIENT EVIDENCE]."
   └─ Injected operator style rules  (from improvement loop)

User prompt
   ├─ Draft type + structural template  (6 supported types)
   ├─ Numbered evidence chunks with source labels + relevance scores
   └─ Explicit instruction: use ONLY the provided evidence
```

**Supported draft types:**

| Type | Sections |
|---|---|
| `title_review_summary` | Property ID, Vesting, Encumbrances, Easements, Issues, Recommendation |
| `case_fact_summary` | Overview, Background, Key Docs, Disputed Facts, Status |
| `notice_summary` | Overview, Basis, Demands, Deadlines, Consequences |
| `document_checklist` | Numbered inventory of all documents found in evidence |
| `internal_memo` | TO/FROM/DATE/RE memo + Purpose, Background, Findings, Recommendations |
| `general` | Free-form structured summary |

**Grounding mechanism:**
- Evidence chunks are numbered and source-labelled in every prompt.
- `[INSUFFICIENT EVIDENCE — REVIEW REQUIRED]` flags gaps rather than allowing fabrication.
- Every response includes the exact `evidence_chunks` used — fully inspectable.

---

### 4. Improvement Loop (`src/improvement/loop.py`)

**Responsibility:** Capture edits → extract rules → store → inject into future prompts.

**Full cycle:**
```
POST /improvement/edit  (original_text + edited_text)
   │
   ├─ 1. CAPTURE
   │      SequenceMatcher similarity < 0.97 → edit is substantial
   │      Compute unified diff → summarise added/removed lines
   │      Store in SQLite: edits table
   │
   ├─ 2. LEARN  (Claude-powered)
   │      Prompt: "What reusable style rules does this edit reveal?"
   │      Claude returns JSON array of rule strings
   │
   ├─ 3. DEDUPLICATE
   │      SequenceMatcher each new rule against existing ones
   │      similarity > 0.80 → skip (already known)
   │
   └─ 4. STORE
          INSERT into style_rules table
          {rule_id, draft_type, rule_text, confidence, active=1}

At generation time:
   get_active_rules(draft_type)
      → injected into system prompt as "OPERATOR STYLE RULES"
      → Claude follows them automatically in every subsequent draft
```

**SQLite schema (3 tables):**

```sql
edits        — edit_id, draft_id, draft_type, original, edited, diff, note
style_rules  — rule_id, draft_type, rule_text, confidence, active, source_edit_ids
rule_usage   — rule_id, draft_id, applied_at, was_helpful
```

**Why prompt injection over fine-tuning:**
- Works immediately — no training data accumulation or retraining cycles needed.
- Fully auditable — every rule is human-readable and can be deactivated via API.
- Rules are typed per `draft_type`, so title-review rules don't pollute memo generation.

---

### 5. API Layer (`src/api/`)

FastAPI with full OpenAPI docs at `http://localhost:8000/docs`.

| Group | Endpoints |
|---|---|
| Documents | `POST /documents/upload`, `POST /documents/process-directory`, `GET /documents`, `DELETE /documents/{id}` |
| Retrieval | `POST /retrieve` |
| Drafts | `POST /drafts/generate`, `GET /drafts/{id}`, `GET /drafts` |
| Improvement | `POST /improvement/edit`, `GET /improvement/rules`, `GET /improvement/edits`, `DELETE /improvement/rules/{id}`, `GET /improvement/stats` |
| System | `GET /health`, `GET /draft-types` |

---

## End-to-End Data Flow

```
1. INGEST
   PDF uploaded → DocumentProcessor → chunks → FAISS indexed + metadata.db

2. RETRIEVE
   Query → embed → FAISS search → top-K chunks with source attribution

3. GENERATE
   Chunks + style rules → Groq (Llama 3.3 70B) → grounded draft + evidence list

4. EDIT
   Operator edits draft → ImprovementLoop captures diff → Claude extracts rules

5. IMPROVE
   Next generation auto-injects learned rules → better output without re-correction
```

---

## Tradeoffs and Assumptions

| Decision | Choice | Alternative | Reason |
|---|---|---|---|
| Vector index | FAISS IndexFlatIP | Pinecone, Weaviate, ChromaDB | Zero infrastructure, exact cosine, portable binary file |
| Metadata store | SQLite alongside FAISS | Store in FAISS payload | FAISS is numeric-only; SQLite is the natural sidecar |
| Embeddings | all-MiniLM-L6-v2 | text-embedding-3-small | No API cost, runs locally, 384-dim is sufficient |
| Fallback embedder | TFIDFEmbedder (built-in) | None | System works in fully offline/restricted environments |
| Generation | Groq (Llama 3.3 70B) | GPT-4o | Per assessment requirement |
| Rule dedup | SequenceMatcher | Embedding similarity | Avoids extra API call; rule set stays small |
| Persistence | SQLite | Postgres | Zero config, portable, no server required |
| OCR | Tesseract | AWS Textract, Azure | Free, offline, no cloud dependency |
| Chunking | Paragraph-first | Fixed-size sliding window | Preserves semantic coherence of legal clauses |
| Draft cache | In-memory dict | SQLite | Sufficient for session scope; SQLite migration is trivial |

---

## Scalability Path

- **FAISS**: swap `IndexFlatIP` for `IndexIVFFlat` or `IndexHNSWFlat` for ANN search at millions of vectors — same API.
- **Embeddings**: swap `TFIDFEmbedder` / `all-MiniLM-L6-v2` for any `sentence-transformers`-compatible model with one config change.
- **Metadata**: `RetrievalEngine._meta_conn()` can be pointed at Postgres with a 3-line change.
- **Processor**: stateless — trivially parallelisable with `concurrent.futures.ProcessPoolExecutor`.
- **Improvement rules**: typed per draft_type; adding new types requires only a new entry in `_DRAFT_INSTRUCTIONS`.
