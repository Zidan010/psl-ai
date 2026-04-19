"""
API Schemas
===========
Pydantic request and response models for all endpoints.

Every response includes a 'description' field that explains in plain English
what the response contains and what to do with it next.
"""
from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field


# ── Documents ─────────────────────────────────────────────────────────────────

class ProcessResponse(BaseModel):
    document_id: str = Field(description="Use this ID to filter retrieval or delete this document later")
    filename: str
    total_pages: int
    total_chunks: int = Field(description="Number of sentence-level chunks indexed into FAISS")
    char_count: int
    extraction_methods: dict[str, int] = Field(
        description="How each page was extracted: 'direct' (PyMuPDF) or 'ocr' (Tesseract)"
    )
    structured_metadata: dict = Field(
        description="Automatically extracted fields: dates, monetary amounts, reference numbers, parties, document type"
    )
    processing_notes: list[str] = Field(
        description="Warnings or notes from processing (e.g. which pages needed OCR)"
    )
    message: str


class DocumentListItem(BaseModel):
    document_id: str
    filename: str
    chunk_count: int


# ── Retrieval ─────────────────────────────────────────────────────────────────

class RetrieveRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        description=(
            "A plain English question or search phrase. "
            "The system finds the most relevant passages from your indexed documents. "
            "Example: 'What liens are outstanding on the property?'"
        )
    )
    top_k: int = Field(
        default=5, ge=1, le=20,
        description="How many chunks to return. Default 5 is usually enough for a draft."
    )
    document_ids: Optional[list[str]] = Field(
        default=None,
        description="Restrict search to specific documents. Leave empty to search all."
    )
    semantic_weight: float = Field(
        default=0.7, ge=0.0, le=1.0,
        description=(
            "Balance between semantic search (meaning-based) and keyword search (exact terms). "
            "0.7 = 70% semantic + 30% keyword. "
            "Use higher values when the query uses different words than the document. "
            "Use lower values when you know the exact legal term to look for."
        )
    )
    mmr_lambda: float = Field(
        default=0.6, ge=0.0, le=1.0,
        description=(
            "Controls result diversity (MMR). "
            "1.0 = return the most relevant chunks even if they repeat the same content. "
            "0.6 = balance relevance with diversity (recommended). "
            "0.0 = maximise diversity even at the cost of relevance."
        )
    )


class ChunkResult(BaseModel):
    chunk_id: str
    document_id: str
    filename: str = Field(description="Source document this chunk came from")
    text: str = Field(description="The actual passage from the document")
    chunk_index: int = Field(description="Position of this chunk within its document")
    relevance_score: float = Field(
        description="Final hybrid score (0–1). Combines semantic similarity + keyword match."
    )
    bm25_score: float = Field(
        description="Keyword match score (0–1). How well the query's exact words appear in this chunk."
    )


class RetrieveResponse(BaseModel):
    query: str
    total_found: int
    retrieval_pipeline: str = Field(
        description="Describes the retrieval method used"
    )
    chunks: list[ChunkResult]


# ── Draft Generation ──────────────────────────────────────────────────────────

class GenerateDraftRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=5,
        description=(
            "Describe what the draft should cover. This is different from /retrieve — "
            "retrieval finds raw passages, but /drafts/generate uses those passages to "
            "write a structured document (memo, summary, checklist, etc). "
            "Example: 'Write an internal memo summarising the outstanding title issues for the Fifth Avenue property.'"
        )
    )
    draft_type: str = Field(
        default="general",
        description=(
            "The type of document to produce. Each type has a predefined structure:\n"
            "  title_review_summary — property, vesting, encumbrances, easements, recommendation\n"
            "  case_fact_summary    — parties, facts, key documents, disputes, status\n"
            "  notice_summary       — notice type, basis, demands, deadlines, consequences\n"
            "  document_checklist   — inventory of all documents found in the evidence\n"
            "  internal_memo        — TO/FROM/RE memo with findings and recommendations\n"
            "  general              — free-form structured summary (use when unsure)"
        )
    )
    document_ids: Optional[list[str]] = Field(
        default=None,
        description="Restrict evidence retrieval to specific documents. Leave empty to use all."
    )
    top_k: int = Field(
        default=6, ge=1, le=20,
        description="How many evidence chunks to retrieve and pass to the model."
    )


class EvidenceChunk(BaseModel):
    chunk_id: str
    filename: str = Field(description="Source document")
    relevance_score: float = Field(description="How relevant this passage was to the query")
    snippet: str = Field(description="First 200 chars of the passage used as evidence")


class GenerateDraftResponse(BaseModel):
    draft_id: str = Field(
        description=(
            "Save this ID. You need it when submitting your edited version to "
            "POST /improvement/edit so the system can learn from your changes."
        )
    )
    draft_type: str
    query: str
    draft_text: str = Field(
        description=(
            "The generated draft document. Every claim is grounded in the evidence chunks below. "
            "Sections with [INSUFFICIENT EVIDENCE] mean the source documents don't contain "
            "enough information — those sections need manual completion."
        )
    )
    evidence_chunks: list[EvidenceChunk] = Field(
        description=(
            "The exact passages from your documents that the draft was based on. "
            "Use these to verify claims in the draft against the source material."
        )
    )
    style_rules_applied: list[str] = Field(
        description=(
            "Style rules learned from previous operator edits that were applied to this draft. "
            "Empty on first use — grows as you submit edits via POST /improvement/edit."
        )
    )
    document_ids: list[str]
    model_used: str
    warnings: list[str]


# ── Improvement Loop ──────────────────────────────────────────────────────────

class CaptureEditRequest(BaseModel):
    draft_id: str = Field(
        ...,
        description="The draft_id from the POST /drafts/generate response"
    )
    draft_type: str = Field(
        ...,
        description="The draft_type of the draft you edited (e.g. 'case_fact_summary')"
    )
    original_text: str = Field(
        ..., min_length=10,
        description="The exact draft_text from the generate response — do not modify this"
    )
    edited_text: str = Field(
        ..., min_length=10,
        description=(
            "Your corrected version of the draft. "
            "The system will diff this against the original, ask the LLM what rules "
            "the changes reveal, and store those rules. "
            "Future drafts of the same type will automatically follow your preferences."
        )
    )
    operator_note: str = Field(
        default="",
        description=(
            "Optional: briefly describe what you changed and why. "
            "Example: 'Moved recommendation to top, added bold status labels.' "
            "This helps the LLM extract better rules."
        )
    )


class CaptureEditResponse(BaseModel):
    edit_id: str
    draft_type: str
    diff_summary: str = Field(
        description="A human-readable summary of what changed between the original and edited draft"
    )
    rules_extracted: int = Field(
        description=(
            "Number of new style rules learned from this edit. "
            "These rules will be automatically applied to all future drafts of this type."
        )
    )
    rules_learned: list[str] = Field(
        description="The actual rule texts that were just learned (empty if none were extracted)"
    )
    message: str


class StyleRuleItem(BaseModel):
    rule_id: str = Field(description="Use this to deactivate the rule via DELETE /improvement/rules/{rule_id}")
    draft_type: str = Field(description="This rule applies to drafts of this type ('global' = all types)")
    rule_text: str = Field(description="The rule that gets injected into the system prompt before generating")
    confidence: float
    active: bool = Field(description="Inactive rules are not applied. Deactivate bad rules to stop them being used.")
    source_edit_ids: list[str]


class EditItem(BaseModel):
    edit_id: str
    draft_id: str
    draft_type: str
    diff_summary: str
    operator_note: str
    created_at: float


class ImprovementStatsResponse(BaseModel):
    total_edits_captured: int = Field(description="Total number of operator edits submitted")
    active_style_rules: int = Field(description="Number of rules currently being applied to drafts")
    edits_by_draft_type: dict[str, int]
    explanation: str = Field(
        description="Plain-English explanation of the current improvement state"
    )


# ── System ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    index_stats: dict
    improvement_stats: dict
