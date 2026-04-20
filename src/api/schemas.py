"""
API Schemas
===========
Pydantic request and response models for all endpoints.
All required fields are explicitly required (no empty defaults).
Validated at the boundary so bad input never reaches the core logic.
"""
from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator

VALID_DRAFT_TYPES = {
    "title_review_summary",
    "case_fact_summary",
    "notice_summary",
    "document_checklist",
    "internal_memo",
    "general",
}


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
        description="Automatically extracted fields: dates, amounts, reference numbers, parties, document type"
    )
    processing_notes: list[str] = Field(
        description="Warnings from processing (e.g. which pages needed OCR)"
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
            "Example: 'What liens are outstanding on the property?'"
        )
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="How many results to return (1–20). Default is 5."
    )
    document_ids: Optional[list[str]] = Field(
        default=None,
        description="Restrict search to specific document IDs. Leave empty to search all indexed documents."
    )

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be empty or whitespace only")
        return v.strip()


class ChunkResult(BaseModel):
    chunk_id: str
    document_id: str
    filename: str = Field(description="Source document this chunk came from")
    text: str = Field(description="The actual passage from the document")
    chunk_index: int = Field(description="Position of this chunk within its document")
    relevance_score: float = Field(description="Relevance score (0–1). Higher is more relevant.")
    bm25_score: float = Field(description="Keyword match score (0–1)")


class RetrieveResponse(BaseModel):
    query: str
    total_found: int
    retrieval_pipeline: str = Field(description="Describes the retrieval method used")
    chunks: list[ChunkResult]


# ── Draft Generation ──────────────────────────────────────────────────────────

class GenerateDraftRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=5,
        description=(
            "Describe what the draft should cover. "
            "Example: 'Write an internal memo summarising the outstanding title issues for the Fifth Avenue property.'"
        )
    )
    draft_type: str = Field(
        default="general",
        description=(
            "The type of document to produce:\n"
            "  title_review_summary — property, vesting, encumbrances, easements, recommendation\n"
            "  case_fact_summary    — parties, facts, key documents, disputes, status\n"
            "  notice_summary       — notice type, basis, demands, deadlines, consequences\n"
            "  document_checklist   — inventory of all documents found in the evidence\n"
            "  internal_memo        — TO/FROM/RE memo with findings and recommendations\n"
            "  general              — free-form structured summary (default)"
        )
    )
    document_ids: Optional[list[str]] = Field(
        default=None,
        description="Restrict evidence to specific document IDs. Leave empty to use all indexed documents."
    )
    top_k: int = Field(
        default=6,
        ge=1,
        le=20,
        description="How many evidence passages to retrieve (1–20). Default is 6."
    )

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be empty or whitespace only")
        return v.strip()

    @field_validator("draft_type")
    @classmethod
    def draft_type_must_be_valid(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in VALID_DRAFT_TYPES:
            raise ValueError(
                f"'{v}' is not a valid draft_type. "
                f"Choose one of: {', '.join(sorted(VALID_DRAFT_TYPES))}"
            )
        return v


class EvidenceChunk(BaseModel):
    chunk_id: str
    filename: str = Field(description="Source document")
    relevance_score: float = Field(description="How relevant this passage was to the query")
    snippet: str = Field(description="First 200 characters of the passage used as evidence")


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
            "Use these to verify any claim in the draft against the source material."
        )
    )
    style_rules_applied: list[str] = Field(
        description=(
            "Style rules learned from previous edits that were applied to this draft. "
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
        min_length=1,
        description="The draft_id from the POST /drafts/generate response"
    )
    draft_type: str = Field(
        ...,
        description=(
            "The draft_type of the draft you edited. "
            f"Must be one of: {', '.join(sorted(VALID_DRAFT_TYPES))}"
        )
    )
    original_text: str = Field(
        ...,
        min_length=10,
        description="The exact draft_text from the generate response — do not modify this"
    )
    edited_text: str = Field(
        ...,
        min_length=10,
        description="Your corrected version of the draft"
    )
    operator_note: str = Field(
        default="",
        description=(
            "Optional: briefly describe what you changed and why. "
            "Example: 'Moved recommendation to top, added bold status labels.' "
            "Helps the system extract better rules."
        )
    )

    @field_validator("draft_type")
    @classmethod
    def draft_type_must_be_valid(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in VALID_DRAFT_TYPES:
            raise ValueError(
                f"'{v}' is not a valid draft_type. "
                f"Choose one of: {', '.join(sorted(VALID_DRAFT_TYPES))}"
            )
        return v

    @field_validator("draft_id")
    @classmethod
    def draft_id_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("draft_id must not be empty")
        return v.strip()

    @model_validator(mode="after")
    def original_and_edited_must_differ(self) -> "CaptureEditRequest":
        if self.original_text.strip() == self.edited_text.strip():
            raise ValueError(
                "original_text and edited_text are identical. "
                "Submit a version you have actually edited."
            )
        return self


class CaptureEditResponse(BaseModel):
    edit_id: str
    draft_type: str
    diff_summary: str = Field(
        description="A human-readable summary of what changed between the original and edited draft"
    )
    rules_extracted: int = Field(
        description="Number of new style rules learned from this edit"
    )
    rules_learned: list[str] = Field(
        description="The actual rule texts just learned (empty if none were extracted)"
    )
    message: str


class StyleRuleItem(BaseModel):
    rule_id: str = Field(description="Use this to deactivate the rule via DELETE /improvement/rules/{rule_id}")
    draft_type: str = Field(description="This rule applies to drafts of this type")
    rule_text: str = Field(description="The rule injected into the system prompt before generating")
    confidence: float
    active: bool = Field(description="Inactive rules are not applied to new drafts")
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
    explanation: str = Field(description="Plain-English explanation of the current improvement state")


# ── System ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    index_stats: dict
    improvement_stats: dict
