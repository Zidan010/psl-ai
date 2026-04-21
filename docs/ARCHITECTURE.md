# Architecture Overview - PSL AI Document System

## High-Level Design

```
┌──────────────────────────────────────────────────────────────────────┐
│                   Pearson Specter Litt AI System                     │
│                                                                      │
│  ┌─────────────┐   ┌─────────────┐   ┌──────────────────────────┐    │
│  │  /documents │   │  /retrieve  │   │     /drafts/generate     │    │
│  │  (FastAPI)  │   │  (FastAPI)  │   │       (FastAPI)          │    │
│  └──────┬──────┘   └──────┬──────┘   └────────────┬─────────────┘    │
│         │                 │                       │                  │
│  ┌──────▼──────┐   ┌──────▼──────┐   ┌────────────▼─────────────┐    │
│  │  Document   │   │  Retrieval  │   │     Draft Generator      │    │
│  │  Processor  │──▶│   Engine    │──▶│   (Groq - Llama 3.3 70B) │   │
│  └─────────────┘   └─────────────┘   └────────────┬─────────────┘    │
│         │                 │                        │                 │
│  ┌──────▼──────┐   ┌──────▼──────┐   ┌────────────▼─────────────┐    │
│  │ PyMuPDF +   │   │    FAISS    │   │    Improvement Loop      │    │
│  │ Tesseract   │   │ IndexFlatIP │   │  (Groq + JSON stores)    │    │
│  └─────────────┘   │  +          │   └──────────────────────────┘    │
│                    │  JSON       │                                   │
│                    │  metadata   │                                   │
│                    └─────────────┘                                   │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Persistence Layout

```
data/
├── raw/                        ← input PDFs (uploaded or generated)
├── processed/                  ← per-document JSON (text + metadata + chunks)
├── faiss_index/
│   ├── index.faiss             ← FAISS binary index (float32 vectors only)
│   └── metadata.json           ← maps faiss_id → chunk text + metadata
├── edits.json                  ← all captured operator edit records
└── rules.json                  ← all learned style rules (active + inactive)
└── samples/                    ← all sample input output json
```

---

## Module Breakdown

### 1. Document Processor (`src/document_processor/processor.py`)

**Responsibility:** PDF → clean text → structured metadata → sentence-level chunks.

```
PDF file
   │
   ├─ PyMuPDF direct text extraction  (primary, fast)
   │     └─ Page yields < 50 chars → OCR fallback via Tesseract
   │           └─ Page rendered at 2× zoom → Tesseract --oem 3 --psm 6
   │
   ├─ Text cleaning
   │     ├─ NFKD unicode normalisation
   │     ├─ Ligature replacement  (ﬁ→fi, ﬀ→ff, æ→ae …)
   │     ├─ Bullet and special character normalisation
   │     ├─ Control character stripping  (\x00–\x1f except \n \t)
   │     ├─ Hyphenation repair  (infor-\nmation → information)
   │     ├─ Page number removal  ("Page 3 of 10" → removed)
   │     └─ Repeated header/footer removal  (lines on 3+ pages → removed)
   │
   ├─ Confidence scoring  (printable-char ratio + average word length)
   │
   ├─ Structured metadata extraction  (generic regex, works on any document)
   │     ├─ Reference / matter numbers
   │     ├─ Dates  (multiple formats)
   │     ├─ Monetary amounts
   │     ├─ Parties  (TO:, FROM:, Plaintiff, Defendant …)
   │     ├─ Document type
   │     ├─ Email addresses
   │     └─ Phone numbers
   │
   └─ Sentence-aware sliding-window chunking
         ├─ Split on sentence boundaries (./?/! + space + capital)
         ├─ Abbreviation-aware  (Mr., Dr., LLC., etc. not treated as endings)
         ├─ Target size: 300 chars per chunk (~2–4 sentences)
         ├─ Overlap: 2 sentences carried into the next chunk
         └─ Saved as JSON → data/processed/<doc_id>.json
```

**Why sentence-level chunking over paragraph chunking?**
A paragraph chunk can contain 4–5 unrelated clauses. When embedded as one vector, the embedding averages across all those meanings, making retrieval imprecise. Sentence chunks (50–150 chars) capture one idea each, so their embeddings are sharp and retrieval is accurate.

**Key design choices:**
- OCR activates only on sparse pages - clean PDFs are never slowed by Tesseract.
- Chunking is idempotent - re-processing the same file produces identical chunk IDs.
- Processing results are saved as human-inspectable JSON in `data/processed/`.

---

### 2. Retrieval Engine (`src/retrieval/engine.py`)

**Responsibility:** Embed chunks → FAISS index → three-stage retrieval → source attribution.

**Three-stage pipeline:**

```
Query string
   │
   ├─ Stage 1: FAISS dense search
   │     ├─ Embed query with sentence-transformers (all-MiniLM-L6-v2, 384-dim)
   │     ├─ L2-normalise → cosine similarity via inner product
   │     └─ Fetch top_k × 4 candidates  (over-fetch for reranking headroom)
   │
   ├─ Stage 2: BM25 keyword scoring
   │     ├─ Score each candidate by exact keyword frequency
   │     ├─ Catches precise legal terms that semantic search may miss
   │     └─ Hybrid score = 70% semantic + 30% BM25
   │
   └─ Stage 3: MMR diversity reranking
         ├─ Prevents returning near-identical chunks from the same paragraph
         ├─ Balances relevance with coverage across different evidence sections
         └─ Returns final top-K diverse, relevant chunks
```

**Why FAISS?**
- Runs entirely in-process - no database server required.
- `IndexFlatIP` on L2-normalised vectors = exact cosine similarity.
- Binary index file (`index.faiss`) is portable and loads in milliseconds.

**Two-file storage - why FAISS needs a sidecar:**

FAISS stores only float32 vectors - it has no concept of text or metadata. A JSON sidecar (`metadata.json`) maps the integer vector ID that FAISS returns back to the chunk text, filename, document ID, and chunk index.

| File | Contents | Purpose |
|---|---|---|
| `index.faiss` | Float32 vectors | Fast nearest-neighbour search |
| `metadata.json` | `{faiss_id: {chunk_id, document_id, filename, text, ...}}` | Maps search results back to readable content |

**Embedding backends:**
- Primary: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, fast, high quality)
- Fallback: built-in `TFIDFEmbedder` (1024-dim hashed features, zero network, pure Python + numpy) - activates automatically if the model cannot be downloaded

**Document deletion:**
FAISS `IndexFlatIP` does not support selective deletion. When a document is removed, the engine rebuilds the index from remaining entries in `metadata.json`.

---

### 3. Draft Generator (`src/draft_generator/generator.py`)

**Responsibility:** Retrieved evidence + style rules → structured legal draft via Groq.

**Prompt architecture:**

```
System prompt
   ├─ Senior legal drafter persona at Pearson Specter Litt
   ├─ Strict grounding rules:
   │     "Ground every claim in the EVIDENCE CHUNKS below."
   │     "If evidence is insufficient, write [INSUFFICIENT EVIDENCE]."
   └─ Operator style rules injected here  (learned from past edits)

User prompt
   ├─ Draft type + structural section template
   ├─ Numbered evidence chunks with source filename + relevance score
   └─ Explicit instruction: use ONLY the provided evidence
```

**Supported draft types:**

| Type | Sections produced |
|---|---|
| `title_review_summary` | Property ID, Vesting, Encumbrances, Easements, Issues, Recommendation |
| `case_fact_summary` | Overview, Background, Key Docs, Disputed Facts, Status |
| `notice_summary` | Overview, Basis, Demands, Deadlines, Consequences |
| `document_checklist` | Numbered inventory of all documents found in evidence |
| `internal_memo` | TO/FROM/DATE/RE memo + Purpose, Background, Findings, Recommendations |
| `general` | Free-form structured summary |

**Grounding enforcement:**
- Evidence chunks are numbered and source-labelled in every prompt.
- `[INSUFFICIENT EVIDENCE - REVIEW REQUIRED]` flags gaps instead of allowing fabrication.
- Every response includes the exact `evidence_chunks[]` used - reviewers can verify any claim.

**Model used:** Groq API - `llama-3.3-70b-versatile`

---

### 4. Improvement Loop (`src/improvement/loop.py`)

**Responsibility:** Capture operator edits → extract reusable style rules → inject into future prompts.

**Full cycle:**

```
POST /improvement/edit  (original_text + edited_text)
   │
   ├─ 1. CAPTURE
   │      Check if edit is substantial  (SequenceMatcher similarity < 0.97)
   │      Compute unified diff → summarise added/removed lines
   │      Store in data/edits.json
   │
   ├─ 2. ANALYSE + LEARN  (Groq-powered)
   │      Send diff to Groq: "what reusable style rules does this reveal?"
   │      Groq returns a JSON array of rule strings
   │
   ├─ 3. DEDUPLICATE
   │      Compare each new rule against existing rules
   │      SequenceMatcher similarity > 0.80 → skip  (already known)
   │
   └─ 4. STORE
          Append to data/rules.json
          {rule_id, draft_type, rule_text, confidence, active: true}

At generation time:
   Load active rules for this draft_type from rules.json
      → injected into system prompt as "OPERATOR STYLE RULES"
      → Groq follows them automatically in every subsequent draft
```

**Persistence - why JSON instead of a database:**
Write frequency is low (only on operator submissions) and the dataset is small (tens to hundreds of records). JSON files are zero-dependency, human-inspectable, and trivially portable. `edits.json` and `rules.json` both survive server restarts.

**Why prompt injection over fine-tuning:**
- Rules take effect immediately - no training data accumulation needed.
- Every rule is human-readable and can be deactivated via `DELETE /improvement/rules/{id}`.
- Rules are scoped per `draft_type` - title-review rules don't affect memo generation.

---

### 5. API Layer (`src/api/`)

FastAPI application with full interactive docs at `http://localhost:8000/docs`.

| Group | Endpoints |
|---|---|
| Documents | `POST /documents/upload`, `POST /documents/process-directory`, `GET /documents`, `DELETE /documents/{id}` |
| Retrieval | `POST /retrieve` |
| Drafts | `POST /drafts/generate`, `GET /drafts/{id}`, `GET /drafts`, `GET /draft-types` |
| Improvement | `POST /improvement/edit`, `GET /improvement/rules`, `GET /improvement/edits`, `DELETE /improvement/rules/{id}`, `GET /improvement/stats` |
| System | `GET /health` |

---

## End-to-End Data Flow

```
1. INGEST
   PDF uploaded → DocumentProcessor extracts + cleans + chunks
              → chunks embedded and stored in FAISS + metadata.json

2. RETRIEVE
   Query → sentence-transformers embed → FAISS search
        → BM25 keyword scoring → MMR diversity reranking
        → top-K chunks returned with source filename + relevance score

3. GENERATE
   Chunks + active style rules → Groq (Llama 3.3 70B)
   → structured draft with [INSUFFICIENT EVIDENCE] markers where needed
   → response includes evidence_chunks[] for full source attribution

4. EDIT
   Operator reads draft, makes corrections
   → POST /improvement/edit with original + edited text
   → system diffs them → Groq extracts style rules → saved to rules.json

5. IMPROVE
   Next POST /drafts/generate for same draft_type
   → active rules loaded from rules.json → injected into system prompt
   → draft automatically follows operator preferences
```

---

## Tradeoffs and Assumptions

| Decision | Choice | Alternative considered | Reason |
|---|---|---|---|
| Vector index | FAISS IndexFlatIP | Pinecone, Weaviate, ChromaDB | Zero infrastructure, exact cosine similarity, portable binary |
| Metadata store | JSON file alongside FAISS | Low write frequency, small dataset, zero dependencies |
| Edit/rule store | JSON files (edits.json, rules.json) | Same reasoning - simple, inspectable, no server needed |
| Embeddings | all-MiniLM-L6-v2 (384-dim) | text-embedding-3-small | No API cost, runs locally |
| Fallback embedder | Built-in TFIDFEmbedder | None | System works in offline/restricted environments |
| Retrieval pipeline | FAISS + BM25 + MMR | FAISS alone | BM25 catches exact legal terms; MMR ensures diverse evidence |
| LLM | Groq (Llama 3.3 70B) | GPT-4o, Claude | Fast inference, free tier, sufficient quality |
| Rule application | Prompt injection | Fine-tuning | Immediate effect, fully auditable, no retraining needed |
| OCR | Tesseract | AWS Textract, Azure OCR | Free, offline, no cloud dependency |
| Chunking | Sentence-aware sliding window | Fixed-size paragraph splitting | Sharper embeddings, better retrieval precision |
| Draft cache | In-memory dict | JSON persistence | Sufficient for session scope; easy to extend |

---

## Scalability Path

- **FAISS index**: swap `IndexFlatIP` for `IndexIVFFlat` or `IndexHNSWFlat` for approximate nearest-neighbour search at millions of vectors - same interface, one config change.
- **Embeddings**: replace `all-MiniLM-L6-v2` with any `sentence-transformers`-compatible model by changing `EMBEDDING_MODEL` in `.env`.
- **Metadata/rule stores**: replace `_MetadataStore` and `_JSONStore` with a database-backed equivalent - the interface stays the same.
- **Processor**: stateless - trivially parallelisable with `concurrent.futures.ProcessPoolExecutor`.
- **Draft types**: add a new type by adding one entry to `_DRAFT_INSTRUCTIONS` in `generator.py`.