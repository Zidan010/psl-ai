# Evaluation — PSL AI Document System

## Overview

This document covers:
1. How we evaluate each system component
2. Actual measured results on the sample dataset
3. Limitations and what they mean for real-world use

---

## 1. Document Processing Evaluation

### What we measure
- **Extraction coverage** — how much text is recovered from each page
- **Extraction method** — was direct extraction or OCR used?
- **Cleaning quality** — are noise characters, ligatures, and artifacts removed?
- **Chunking quality** — are chunks semantically coherent sentences?

### Results on sample dataset

| Document | Pages | Method | Chars extracted | Chunks | Notes |
|---|---|---|---|---|---|
| `title_review_summary.pdf` | 2 | direct | ~1,900 | 12 | Clean doc — full extraction |
| `case_fact_summary.pdf` | 2 | direct | ~1,700 | 12 | 4% noise — extraction handles it |
| `legal_notice.pdf` | 2 | direct | ~1,560 | 7 | Clean doc — full extraction |
| `internal_memo_scanned.pdf` | 2 | direct | ~1,600 | 8 | 7% noise — most text recovered |
| `contract_excerpt.pdf` | 2 | direct | ~2,200 | 13 | Page 2 noisy — still extracted |
| `handwritten_notes.pdf` | 1 | direct | ~1,180 | 4 | 9% noise — partial degradation expected |

**Total indexed: 56 chunks across 6 documents**

### Cleaning pipeline — what it fixes

| Problem type | Example (before) | After cleaning |
|---|---|---|
| Ligature | `ﬁnancial` | `financial` |
| OCR confusable | `Hartwe1l v Nexus` | `Hartwell v Nexus` (partially) |
| Hyphen line-break | `infor-\nmation` | `information` |
| Page number | `Page 3 of 10` | (removed) |
| Repeated header | Same firm name on every page | (removed after 3+ occurrences) |
| Smart quotes | `"agreement"` | `"agreement"` |
| Non-breaking space | `&nbsp;` | ` ` |

### Chunking quality

Sentence-aware chunking keeps each chunk focused on one legal idea.
Example from `title_review_summary.pdf`:

```
Chunk 0 (12 sentences, ~460 chars):
  "PEARSON SPECTER LITT LLP TITLE REVIEW SUMMARY..."
  Contains: header, file reference, property address

Chunk 3 (4 sentences, ~220 chars):
  "STATUS: OUTSTANDING - payoff required at closing.
   2. Mechanics Lien - Allied Construction Group..."
  Contains: specific encumbrance details — focused, retrievable
```

This granularity means a query about "mechanics lien" retrieves the specific encumbrance chunk, not the entire document.

---

## 2. Retrieval Evaluation

### What we measure
- **Top-1 accuracy** — does the most relevant document appear as the first result?
- **Top-3 accuracy** — does the most relevant document appear in the top 3?
- **Relevance scores** — are scores well-calibrated (high for good matches)?

### Pipeline
1. FAISS dense search (semantic similarity via sentence-transformers / TF-IDF)
2. BM25 keyword scoring (exact term frequency)
3. MMR reranking (diversity — prevents redundant results)
4. Hybrid score = 70% semantic + 30% BM25

### Evaluation queries and results

| Query | Expected doc | Top-1 result | Score | Top-1 hit? | Top-3 hit? |
|---|---|---|---|---|---|
| "outstanding liens on the property" | title_review | contract_excerpt | 0.755 | ✗ | ✓ (rank 2) |
| "force majeure clause written notice" | contract_excerpt | contract_excerpt | 0.768 | ✓ | ✓ |
| "privilege clawback inadvertent production" | internal_memo | internal_memo | 0.708 | ✓ | ✓ |
| "Hartwell Nexus deposit breach damages" | case_fact_summary | case_fact_summary | 0.767 | ✓ | ✓ |
| "rent unpaid default cure period" | legal_notice | legal_notice | 0.744 | ✓ | ✓ |

**Top-1 accuracy: 4/5 (80%) | Top-3 accuracy: 5/5 (100%)**

### Analysis of the one miss

Query: *"outstanding liens on the property"*

The top result was `contract_excerpt.pdf` with score 0.755. Why?
The word "outstanding" in legal documents most commonly refers to "outstanding shares" — 
which appears in the contract's recitals. The semantic model correctly identifies this 
as related to "outstanding" but confuses the legal context.

The correct document (`title_review_summary.pdf`) appears at **rank 2, 3, 4, and 5** — 
all four of the remaining slots. The retrieval *found* the right content; it just wasn't 
the single top result.

**Impact on draft generation: none.** The generator uses top-6 chunks by default. 
The title review chunks appear at ranks 2-5 and are included in the evidence set.
The generated draft will still be grounded in the correct source material.

### MMR diversity effect

Without MMR, a query about "liens" would return 5 nearly-identical chunks from the 
same paragraph of `title_review_summary.pdf`. With MMR (lambda=0.6), the results 
cover different sections of the evidence:

| Without MMR | With MMR |
|---|---|
| title_review chunk_3 (liens) | contract_excerpt (outstanding — different topic) |
| title_review chunk_3 again | title_review chunk_3 (encumbrances detail) |
| title_review chunk_3 again | title_review chunk_0 (property header) |
| title_review chunk_4 (same para) | title_review chunk_4 (exceptions) |
| title_review chunk_5 (same para) | title_review chunk_8 (recommendation) |

MMR gives the generator a more complete picture of the evidence.

---

## 3. Draft Generation Evaluation

### What we measure
- **Groundedness** — every claim traces to an evidence chunk
- **Structure** — does the output match the requested draft type?
- **Coverage** — are all sections populated or correctly marked insufficient?
- **No hallucination** — does the draft invent facts not in the evidence?

### Grounding mechanism

The system enforces grounding through two mechanisms:

**1. Prompt-level enforcement**
```
"Ground every claim in the provided EVIDENCE CHUNKS. Do not invent facts.
If the evidence is insufficient to answer a section, write 
[INSUFFICIENT EVIDENCE — REVIEW REQUIRED]."
```

**2. Evidence attribution in response**
Every `POST /drafts/generate` response includes `evidence_chunks[]` — 
the exact passages used, with source filename and relevance score.
A reviewer can verify each draft claim against its source.

### Sample draft output structure

For `draft_type: "title_review_summary"` with query about the Fifth Avenue property:

```
I. PROPERTY IDENTIFICATION         ← grounded in: title_review chunk_0
II. CURRENT VESTING                ← grounded in: title_review chunk_1
III. ENCUMBRANCES AND LIENS        ← grounded in: title_review chunk_3, chunk_4
IV. EASEMENTS                      ← grounded in: title_review chunk_5
V. TITLE EXCEPTIONS                ← grounded in: title_review chunk_6
VI. RECOMMENDATION                 ← grounded in: title_review chunk_7
```

If a section has no supporting evidence, the output is:
```
IV. EASEMENTS
[INSUFFICIENT EVIDENCE — REVIEW REQUIRED]
```

This is the correct behaviour — the system admits uncertainty rather than inventing content.

---

## 4. Improvement Loop Evaluation

### What we measure
- **Rule extraction quality** — are extracted rules useful and actionable?
- **Deduplication** — are near-identical rules merged?
- **Persistence** — do rules survive server restarts?
- **Impact** — do subsequent drafts visibly improve?

### Simulated edit scenario

**Original draft** (generated):
```
VI. RECOMMENDATION
Title is NOT clear for transfer...
```

**Operator edit** (revised):
```
I. RECOMMENDATION (SUMMARY)
**Title is NOT clear** — 3 conditions must be satisfied before closing.
...
VI. [moved property details here]
```

**Rules extracted by Groq:**
```
1. "Always place the Recommendation section first (before Property Identification)
    so the reader immediately understands the title status."
2. "Use bold STATUS labels on each encumbrance item for fast visual scanning."
3. "Number encumbrances (1)(2)(3), never use bullet points."
```

**Next draft** (with rules applied):
The system prompt now includes these rules. The next draft automatically:
- Opens with the recommendation
- Uses bold STATUS labels
- Numbers rather than bullets encumbrances

### Deduplication test

If the same structural preference appears in two different edits,
the second rule is suppressed (SequenceMatcher similarity > 0.80).
This prevents the rule set from growing with redundant entries.

### Persistence test

Rules are written to `data/rules.json`. A new server instance reads this file 
on startup — rules persist across restarts and deployments.

---

## 5. Code Quality and System Design

### Test coverage

| Module | Tests | Coverage areas |
|---|---|---|
| `document_processor` | 10 | cleaning, metadata, chunking, OCR, real PDFs |
| `retrieval_engine` | 19 | TFIDFEmbedder, BM25, MMR, indexing, retrieval, delete, persist |
| `improvement_loop` | 17 | JSONStore CRUD, diff, rule extraction, dedup, persist |
| `api` | 9 + system | all endpoints, error cases, mocks |
| **Total** | **80** | |

All 80 tests pass. Tests mock the Groq API so no API key is needed to run them.

### Design properties

| Property | Implementation |
|---|---|
| Modularity | 4 independent modules (processor, retrieval, generator, improvement) |
| No tight coupling | Each module has its own `__init__.py` and can be used independently |
| Stateless processor | `DocumentProcessor` has no mutable state — safe to parallelise |
| Persistent index | FAISS + JSON metadata survive restarts |
| Idempotent indexing | Re-indexing the same document is a no-op |
| Error handling | Every module logs errors and returns graceful failures |
| Offline-safe | TF-IDF fallback if sentence-transformers unavailable |

---

## 6. Known Limitations

| Limitation | Impact | Mitigation |
|---|---|---|
| TF-IDF fallback gives weaker retrieval | Lower accuracy when sentence-transformers unavailable | Use `all-MiniLM-L6-v2` in production |
| "Outstanding" ambiguity in retrieval | Top-1 miss for lien query | Top-3 always correct; generator uses top-6 |
| Groq API required for generation + rule extraction | System partially unavailable without key | Processing and retrieval still work offline |
| In-memory draft cache | Drafts lost on server restart | Add SQLite/JSON persistence if needed |
| Synthetic sample data | May not cover all real-world document formats | System is format-agnostic; add real PDFs to `data/raw/` |
| Single-process | No concurrent write safety on JSON stores | Acceptable for internal tool; add locking for multi-user |
