"""
PSL AI — FastAPI Application
============================
Document understanding and grounded legal drafting workflow.

Endpoint groups:
  /documents   — ingest PDFs into the system
  /retrieve    — search indexed documents for relevant passages
  /drafts      — generate structured legal drafts from evidence
  /improvement — submit edits so the system learns your preferences
  /health      — system status

Typical workflow:
  1. POST /documents/upload          → index a PDF
  2. POST /drafts/generate           → write a grounded draft
  3. Read the draft, edit it
  4. POST /improvement/edit          → the system learns your style
  5. POST /drafts/generate (again)   → draft is now better
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import (
    CaptureEditRequest, CaptureEditResponse,
    ChunkResult, DocumentListItem,
    EditItem, EvidenceChunk,
    GenerateDraftRequest, GenerateDraftResponse,
    HealthResponse, ImprovementStatsResponse,
    ProcessResponse, RetrieveRequest, RetrieveResponse,
    StyleRuleItem,
)
from src.document_processor import DocumentProcessor
from src.draft_generator import DraftGenerator, DRAFT_TYPES
from src.improvement import ImprovementLoop
from src.retrieval import RetrievalEngine
from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="PSL AI — Legal Document System",
    description=__doc__,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# ── Singleton services (lazy-init on first request) ───────────────────────────

_processor:   Optional[DocumentProcessor] = None
_retrieval:   Optional[RetrievalEngine]   = None
_generator:   Optional[DraftGenerator]    = None
_improvement: Optional[ImprovementLoop]   = None
_draft_cache: dict[str, dict]             = {}   # in-memory per session


def get_processor()   -> DocumentProcessor: global _processor;   _processor   = _processor   or DocumentProcessor(); return _processor
def get_retrieval()   -> RetrievalEngine:   global _retrieval;   _retrieval   = _retrieval   or RetrievalEngine();   return _retrieval
def get_generator()   -> DraftGenerator:    global _generator;   settings.validate(); _generator   = _generator   or DraftGenerator(); return _generator
def get_improvement() -> ImprovementLoop:   global _improvement; settings.validate(); _improvement = _improvement or ImprovementLoop(); return _improvement


# ══════════════════════════════════════════════════════════════════════════════
#  DOCUMENTS
#  Upload and index PDF files. Each PDF is extracted, cleaned, chunked into
#  sentence-level pieces, and stored in the FAISS vector index.
# ══════════════════════════════════════════════════════════════════════════════

@app.post(
    "/documents/upload",
    response_model=ProcessResponse,
    tags=["1. Documents"],
    summary="Upload a PDF and index it",
    description=(
        "Accepts a PDF file (digital, scanned, or mixed quality). "
        "Extracts text via PyMuPDF; falls back to Tesseract OCR for scanned pages. "
        "Cleans the text, splits it into sentence-level chunks, embeds each chunk, "
        "and stores the vectors in FAISS. "
        "The document_id in the response is what you use to filter retrieval later."
    ),
)
async def upload_document(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    processor = get_processor()
    retrieval = get_retrieval()

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)

    try:
        result = processor.process(tmp_path)
        result.filename = file.filename
    finally:
        tmp_path.unlink(missing_ok=True)

    if any("ERROR" in n for n in result.processing_notes):
        raise HTTPException(
            status_code=422,
            detail={"message": "Processing failed", "notes": result.processing_notes},
        )

    added = retrieval.index_document(result)
    extraction_methods = {}
    for page in result.pages:
        extraction_methods[page.extraction_method] = extraction_methods.get(page.extraction_method, 0) + 1

    return ProcessResponse(
        document_id=result.document_id,
        filename=result.filename,
        total_pages=result.total_pages,
        total_chunks=len(result.chunks),
        char_count=len(result.full_text),
        extraction_methods=extraction_methods,
        structured_metadata=result.structured_metadata,
        processing_notes=result.processing_notes,
        message=f"Indexed {added} new chunk(s). Document is ready for retrieval and drafting.",
    )


@app.post(
    "/documents/process-directory",
    tags=["1. Documents"],
    summary="Bulk-index all PDFs in a server-side directory",
    description=(
        "Processes every PDF in the given directory path (on the server). "
        "Useful for ingesting the sample dataset: pass directory='./data/raw'. "
        "Same extraction pipeline as /documents/upload."
    ),
)
def process_directory(directory: str = Form(...)):
    if not directory.strip():
        raise HTTPException(status_code=400, detail="directory path must not be empty.")
    directory_path = Path(directory)
    if not directory_path.exists():
        raise HTTPException(status_code=404, detail=f"Directory not found: {directory}")

    processor = get_processor()
    retrieval = get_retrieval()
    results = processor.process_directory(directory_path)

    summary = []
    for result in results:
        added = retrieval.index_document(result)
        summary.append({
            "document_id": result.document_id,
            "filename":    result.filename,
            "pages":       result.total_pages,
            "chunks":      len(result.chunks),
            "indexed":     added,
            "notes":       result.processing_notes,
        })
    return {"processed": len(results), "documents": summary}


@app.get(
    "/documents",
    response_model=list[DocumentListItem],
    tags=["1. Documents"],
    summary="List all indexed documents",
    description="Shows every document currently in the FAISS index with its chunk count.",
)
def list_documents():
    return get_retrieval().list_documents()


@app.delete(
    "/documents/{document_id}",
    tags=["1. Documents"],
    summary="Remove a document from the index",
    description=(
        "Deletes all chunks for this document from FAISS and the metadata store. "
        "Use this to remove a wrong file or re-index an updated version."
    ),
)
def delete_document(document_id: str):
    deleted = get_retrieval().delete_document(document_id)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"No document found: {document_id}")
    return {"message": f"Removed {deleted} chunk(s) for '{document_id}'."}


# ══════════════════════════════════════════════════════════════════════════════
#  RETRIEVE
#  Search the indexed documents for relevant passages.
#  This is the raw search layer — it returns passages, not a drafted document.
#  Use this to explore what the system knows, or to verify evidence quality.
#  The /drafts/generate endpoint calls this automatically.
# ══════════════════════════════════════════════════════════════════════════════

@app.post(
    "/retrieve",
    response_model=RetrieveResponse,
    tags=["2. Retrieve"],
    summary="Search indexed documents for relevant passages",
    description=(
        "Finds the most relevant text passages from your indexed documents for a given query. "
        "Uses a three-stage pipeline: "
        "(1) FAISS vector search for semantic similarity, "
        "(2) BM25 keyword scoring for exact term matches, "
        "(3) MMR reranking to ensure diverse, non-redundant results. "
        "\n\nDifference from /drafts/generate: "
        "/retrieve returns raw passages from your documents. "
        "/drafts/generate calls /retrieve internally, then sends those passages to the LLM "
        "which writes a structured document from them. "
        "\n\nUse /retrieve when you want to inspect the source evidence directly "
        "or verify what the system knows before generating a draft."
    ),
)
def retrieve(request: RetrieveRequest):
    retrieval = get_retrieval()

    # Validate: index must have documents
    if retrieval._index.ntotal == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents are indexed yet. Upload at least one PDF via POST /documents/upload first."
        )

    # Validate: if document_ids provided, check they actually exist
    if request.document_ids:
        indexed_ids = {d["document_id"] for d in retrieval.list_documents()}
        invalid = [d for d in request.document_ids if d not in indexed_ids]
        if invalid:
            raise HTTPException(
                status_code=404,
                detail=f"Document ID(s) not found in index: {invalid}. "
                       f"Available IDs: {sorted(indexed_ids)}"
            )

    chunks = retrieval.retrieve(
        query=request.query,
        top_k=request.top_k,
        document_ids=request.document_ids,
    )
    return RetrieveResponse(
        query=request.query,
        total_found=len(chunks),
        retrieval_pipeline="FAISS dense search → BM25 keyword scoring → MMR diversity reranking",
        chunks=[
            ChunkResult(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                filename=c.filename,
                text=c.text,
                chunk_index=c.chunk_index,
                relevance_score=c.relevance_score,
                bm25_score=c.bm25_score,
            )
            for c in chunks
        ],
    )


# ══════════════════════════════════════════════════════════════════════════════
#  DRAFTS
#  Generate a structured legal document from the evidence in your indexed PDFs.
#
#  How it works:
#    1. The system retrieves the most relevant passages for your query.
#    2. Those passages are sent to the Groq LLM as evidence.
#    3. The LLM writes a structured draft using ONLY those passages.
#    4. Any section without enough evidence gets [INSUFFICIENT EVIDENCE] marker.
#    5. The response includes both the draft and the exact evidence used.
#
#  Why is this different from just asking the LLM directly?
#    If you ask an LLM to write a legal memo without evidence, it will
#    hallucinate facts. This system forces the LLM to ground every claim
#    in your actual documents — the evidence_chunks in the response prove it.
# ══════════════════════════════════════════════════════════════════════════════

@app.post(
    "/drafts/generate",
    response_model=GenerateDraftResponse,
    tags=["3. Drafts"],
    summary="Generate a grounded legal draft from your documents",
    description=(
        "Writes a structured legal document based solely on evidence from your indexed PDFs. "
        "The LLM cannot invent facts — every claim must come from a retrieved passage. "
        "\n\nSteps (automatic): "
        "(1) Retrieve relevant passages for your query, "
        "(2) Apply any style rules you have previously taught the system via /improvement/edit, "
        "(3) Send evidence + rules to Groq LLM, "
        "(4) Return the draft with full evidence attribution. "
        "\n\nAfter reading the draft: if you edit it, submit your changes to "
        "POST /improvement/edit — the system will learn your preferences and apply "
        "them automatically to all future drafts of the same type."
    ),
)
def generate_draft(request: GenerateDraftRequest):
    retrieval   = get_retrieval()
    generator   = get_generator()
    improvement = get_improvement()

    # Validate: index must have documents
    if retrieval._index.ntotal == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents are indexed yet. Upload at least one PDF via POST /documents/upload first."
        )

    # Validate: if document_ids provided, check they actually exist
    if request.document_ids:
        indexed_ids = {d["document_id"] for d in retrieval.list_documents()}
        invalid = [d for d in request.document_ids if d not in indexed_ids]
        if invalid:
            raise HTTPException(
                status_code=404,
                detail=f"Document ID(s) not found in index: {invalid}. "
                       f"Available IDs: {sorted(indexed_ids)}"
            )

    chunks      = retrieval.retrieve(
        query=request.query, top_k=request.top_k, document_ids=request.document_ids
    )
    style_rules = improvement.get_active_rules(request.draft_type)
    result      = generator.generate(
        query=request.query,
        retrieved_chunks=chunks,
        draft_type=request.draft_type,
        style_rules=style_rules,
    )

    if style_rules:
        improvement.record_rule_usage(style_rules, result.draft_id)

    _draft_cache[result.draft_id] = result.to_dict()

    return GenerateDraftResponse(
        draft_id=result.draft_id,
        draft_type=result.draft_type,
        query=result.query,
        draft_text=result.draft_text,
        evidence_chunks=[
            EvidenceChunk(
                chunk_id=e["chunk_id"],
                filename=e["filename"],
                relevance_score=e["relevance_score"],
                snippet=e["snippet"],
            )
            for e in result.evidence_chunks
        ],
        style_rules_applied=result.style_rules_applied,
        document_ids=result.document_ids,
        model_used=result.model_used,
        warnings=result.warnings,
    )


@app.get(
    "/drafts/{draft_id}",
    tags=["3. Drafts"],
    summary="Fetch a previously generated draft",
    description="Retrieve a draft by its ID. Drafts are cached in memory for the current server session.",
)
def get_draft(draft_id: str):
    draft = _draft_cache.get(draft_id)
    if not draft:
        raise HTTPException(status_code=404, detail=f"Draft '{draft_id}' not found in this session.")
    return draft


@app.get(
    "/drafts",
    tags=["3. Drafts"],
    summary="List all drafts generated this session",
)
def list_drafts():
    return [
        {"draft_id": d["draft_id"], "draft_type": d["draft_type"],
         "query": d["query"][:100], "document_ids": d["document_ids"]}
        for d in _draft_cache.values()
    ]


@app.get(
    "/draft-types",
    tags=["3. Drafts"],
    summary="List available draft types",
    description="Each type produces a differently structured document.",
)
def draft_types():
    return {
        "draft_types": {
            "title_review_summary": "Property identification, vesting, encumbrances, easements, recommendation",
            "case_fact_summary":    "Parties, court, background facts, key documents, disputes, current status",
            "notice_summary":       "Notice type, basis, demands made, deadlines, consequences of non-compliance",
            "document_checklist":   "Numbered inventory of all documents found in the evidence",
            "internal_memo":        "TO/FROM/RE memo with purpose, background, findings, and recommendations",
            "general":              "Free-form structured summary — use when unsure which type fits",
        }
    }


# ══════════════════════════════════════════════════════════════════════════════
#  IMPROVEMENT LOOP
#  How the system learns from your edits:
#
#    1. You generate a draft  →  POST /drafts/generate
#    2. You read it and make corrections (reorder sections, fix tone, add detail)
#    3. You submit both versions  →  POST /improvement/edit
#    4. The system diffs them, asks the LLM: "what rules does this edit reveal?"
#    5. Rules are stored in rules.json and applied to every future draft of this type
#
#  Example rules the system might learn:
#    - "Always put the Recommendation section first, before property details"
#    - "Use bold STATUS: labels on each encumbrance"
#    - "Number encumbrances (1)(2)(3), never bullet points"
#
#  The more edits you submit, the better the drafts get.
# ══════════════════════════════════════════════════════════════════════════════

@app.post(
    "/improvement/edit",
    response_model=CaptureEditResponse,
    tags=["4. Improvement"],
    summary="Submit your edited draft so the system can learn from it",
    description=(
        "This is how you teach the system your preferences. "
        "Paste the original draft and your corrected version. "
        "The system will: (1) diff the two versions, "
        "(2) send the diff to Groq and ask what style rules it reveals, "
        "(3) store those rules, "
        "(4) automatically apply them to all future drafts of the same type. "
        "\n\nNote: if you only make trivial changes (typos), no rules are extracted. "
        "Structural changes (reordering sections, changing formatting, adding/removing content) "
        "produce the most useful rules."
    ),
)
def capture_edit(request: CaptureEditRequest):
    improvement = get_improvement()

    rules_before = improvement.get_active_rules(request.draft_type)
    edit_record  = improvement.capture_edit(
        draft_id=request.draft_id,
        draft_type=request.draft_type,
        original_text=request.original_text,
        edited_text=request.edited_text,
        operator_note=request.operator_note,
    )
    rules_after  = improvement.get_active_rules(request.draft_type)
    new_rules    = [r for r in rules_after if r not in rules_before]

    return CaptureEditResponse(
        edit_id=edit_record.edit_id,
        draft_type=request.draft_type,
        diff_summary=edit_record.diff_summary,
        rules_extracted=len(new_rules),
        rules_learned=new_rules,
        message=(
            f"Edit captured. {len(new_rules)} new rule(s) learned. "
            f"Total active rules for '{request.draft_type}': {len(rules_after)}. "
            + ("These rules will be applied to your next draft automatically."
               if new_rules else
               "No new rules extracted — try making more structural edits.")
        ),
    )


@app.get(
    "/improvement/rules",
    response_model=list[StyleRuleItem],
    tags=["4. Improvement"],
    summary="List all active style rules",
    description=(
        "Shows every rule the system has learned from your edits. "
        "These rules are injected into the system prompt before each draft generation. "
        "If a rule is wrong or unhelpful, deactivate it with "
        "DELETE /improvement/rules/{rule_id}."
    ),
)
def list_rules(
    draft_type: Optional[str] = Query(default=None, description="Filter by draft type"),
    active_only: bool = Query(default=True),
):
    rules = get_improvement().list_rules(draft_type=draft_type, active_only=active_only)
    return [
        StyleRuleItem(
            rule_id=r["rule_id"],
            draft_type=r["draft_type"],
            rule_text=r["rule_text"],
            confidence=r["confidence"],
            active=bool(r["active"]),
            source_edit_ids=r["source_edit_ids"],
        )
        for r in rules
    ]


@app.get(
    "/improvement/edits",
    response_model=list[EditItem],
    tags=["4. Improvement"],
    summary="List all captured operator edits",
    description="History of every edit submission. Useful for auditing what the system has learned.",
)
def list_edits(draft_type: Optional[str] = Query(default=None)):
    edits = get_improvement().list_edits(draft_type=draft_type)
    return [
        EditItem(
            edit_id=e["edit_id"], draft_id=e["draft_id"],
            draft_type=e["draft_type"], diff_summary=e["diff_summary"],
            operator_note=e["operator_note"], created_at=e["created_at"],
        )
        for e in edits
    ]


@app.delete(
    "/improvement/rules/{rule_id}",
    tags=["4. Improvement"],
    summary="Deactivate a style rule",
    description=(
        "If the system learned a bad rule (e.g. one that makes drafts worse), "
        "deactivate it here. Deactivated rules are no longer injected into prompts "
        "but remain in the database for audit purposes."
    ),
)
def deactivate_rule(rule_id: str):
    success = get_improvement().deactivate_rule(rule_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Rule '{rule_id}' not found.")
    return {"message": f"Rule '{rule_id}' deactivated. It will no longer be applied to drafts."}


@app.get(
    "/improvement/stats",
    response_model=ImprovementStatsResponse,
    tags=["4. Improvement"],
    summary="Improvement loop statistics",
)
def improvement_stats():
    stats = get_improvement().get_improvement_stats()
    n_edits = stats["total_edits_captured"]
    n_rules = stats["active_style_rules"]
    if n_edits == 0:
        explanation = "No edits submitted yet. Generate a draft and submit your corrections to start improving."
    elif n_rules == 0:
        explanation = f"{n_edits} edit(s) captured but no rules extracted yet. Try making structural changes."
    else:
        explanation = (
            f"{n_edits} edit(s) have taught the system {n_rules} style rule(s). "
            "These rules are automatically applied to every new draft."
        )
    return ImprovementStatsResponse(
        total_edits_captured=n_edits,
        active_style_rules=n_rules,
        edits_by_draft_type=stats["edits_by_draft_type"],
        explanation=explanation,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  SYSTEM
# ══════════════════════════════════════════════════════════════════════════════

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["5. System"],
    summary="System health check",
)
def health():
    try:
        idx_stats = get_retrieval().collection_stats()
    except Exception as e:
        idx_stats = {"error": str(e)}
    try:
        imp_stats = get_improvement().get_improvement_stats()
    except Exception as e:
        imp_stats = {"error": str(e)}
    return HealthResponse(status="ok", index_stats=idx_stats, improvement_stats=imp_stats)
