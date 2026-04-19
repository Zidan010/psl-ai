"""
Draft Generator Module
======================
Generates grounded legal draft documents using:
  - Retrieved evidence chunks as context
  - Operator-learned style rules from the improvement loop
  - Groq API (llama-3.3-70b-versatile) for generation
  - Structured outputs with evidence citations

Supported draft types:
  title_review_summary | case_fact_summary | notice_summary
  document_checklist   | internal_memo     | general
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Optional

from groq import Groq, APIError

from src.retrieval.engine import RetrievedChunk
from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

DRAFT_TYPES = {
    "title_review_summary",
    "case_fact_summary",
    "notice_summary",
    "document_checklist",
    "internal_memo",
    "general",
}


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class DraftResult:
    draft_id: str
    draft_type: str
    query: str
    draft_text: str
    evidence_chunks: list[dict]      # chunk_id, filename, snippet, relevance
    model_used: str
    style_rules_applied: list[str] = field(default_factory=list)
    document_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "draft_id": self.draft_id,
            "draft_type": self.draft_type,
            "query": self.query,
            "draft_text": self.draft_text,
            "evidence_chunks": self.evidence_chunks,
            "model_used": self.model_used,
            "style_rules_applied": self.style_rules_applied,
            "document_ids": self.document_ids,
            "warnings": self.warnings,
        }


# ── Prompt templates ──────────────────────────────────────────────────────────

_SYSTEM_BASE = """You are a senior legal document drafter at Pearson Specter Litt LLP.
Your job is to produce clear, structured, and accurate draft legal documents based ONLY on the evidence provided.

STRICT RULES:
1. Ground every claim in the provided EVIDENCE CHUNKS. Do not invent facts.
2. If the evidence is insufficient to answer a section, write [INSUFFICIENT EVIDENCE — REVIEW REQUIRED].
3. Do not add legal conclusions unsupported by the evidence.
4. Use formal, precise legal language appropriate to the document type.
5. Structure the output clearly with headers and numbered sections where appropriate.
"""

_DRAFT_INSTRUCTIONS: dict[str, str] = {
    "title_review_summary": """
Draft a TITLE REVIEW SUMMARY with these sections:
I. Property Identification
II. Current Vesting / Ownership
III. Encumbrances and Liens
IV. Easements and Restrictions
V. Title Exceptions and Issues Identified
VI. Recommendation (Clear / Not Clear for Transfer)
""",
    "case_fact_summary": """
Draft a CASE FACT SUMMARY with these sections:
I. Case Overview (parties, court, matter number)
II. Background Facts
III. Key Documents
IV. Disputed Facts / Issues
V. Current Status
""",
    "notice_summary": """
Draft a NOTICE SUMMARY with these sections:
I. Notice Overview (type, date, parties)
II. Basis for Notice (obligation breached)
III. Demands Made
IV. Deadlines and Cure Period
V. Consequences of Non-Compliance
""",
    "document_checklist": """
Draft a DOCUMENT CHECKLIST from the evidence.
For each document identified list:
- Document Name / Type
- Date (if available)
- Reference Number (if available)
- Status (Present / Referenced / Missing)
- Notes
Format as a numbered list.
""",
    "internal_memo": """
Draft an INTERNAL MEMORANDUM:
MEMORANDUM
TO:   [infer from context or leave blank]
FROM: [infer from context or leave blank]
DATE: [infer from context or leave blank]
RE:   [infer from context]
---
I. Purpose
II. Background
III. Findings
IV. Recommendations
""",
    "general": """
Draft a structured legal summary from the provided evidence.
Include all relevant facts, parties, dates, and issues.
Use clear sections with headings.
""",
}


# ── Generator ─────────────────────────────────────────────────────────────────

class DraftGenerator:
    """
    Generates grounded legal drafts from retrieved evidence via Groq API.

    Usage:
        generator = DraftGenerator()
        result = generator.generate(
            query="Summarise outstanding liens on the property",
            retrieved_chunks=chunks,
            draft_type="title_review_summary",
        )
    """

    def __init__(self):
        self._client = Groq(api_key=settings.GROQ_API_KEY)
        self._model = settings.GROQ_MODEL

    def generate(
        self,
        query: str,
        retrieved_chunks: list[RetrievedChunk],
        draft_type: str = "general",
        style_rules: Optional[list[str]] = None,
        draft_id: Optional[str] = None,
    ) -> DraftResult:
        """
        Generate a grounded draft document.

        Args:
            query:            The user's request / instructions.
            retrieved_chunks: Evidence from the retrieval engine.
            draft_type:       One of DRAFT_TYPES.
            style_rules:      Operator-learned rules injected into the prompt.
            draft_id:         Optional ID; generated deterministically if omitted.
        """
        if draft_type not in DRAFT_TYPES:
            logger.warning(f"Unknown draft_type '{draft_type}' — defaulting to 'general'")
            draft_type = "general"

        style_rules = style_rules or []
        draft_id = draft_id or self._make_draft_id(query, draft_type)

        if not retrieved_chunks:
            logger.warning("No evidence chunks provided — draft will be sparse.")

        system_prompt = self._build_system_prompt(style_rules)
        user_prompt   = self._build_user_prompt(query, retrieved_chunks, draft_type)

        logger.info(
            f"Generating '{draft_type}' draft | "
            f"{len(retrieved_chunks)} evidence chunk(s) | "
            f"{len(style_rules)} style rule(s) | model={self._model}"
        )

        warnings: list[str] = []
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                max_tokens=settings.MAX_DRAFT_TOKENS,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ],
            )
            draft_text = response.choices[0].message.content or ""
        except APIError as exc:
            logger.error(f"Groq API error: {exc}")
            draft_text = f"[DRAFT GENERATION FAILED: {exc}]"
            warnings.append(str(exc))

        evidence_summary = [
            {
                "chunk_id":        c.chunk_id,
                "filename":        c.filename,
                "relevance_score": c.relevance_score,
                "snippet":         c.text[:200] + ("..." if len(c.text) > 200 else ""),
            }
            for c in retrieved_chunks
        ]

        return DraftResult(
            draft_id=draft_id,
            draft_type=draft_type,
            query=query,
            draft_text=draft_text,
            evidence_chunks=evidence_summary,
            model_used=self._model,
            style_rules_applied=style_rules,
            document_ids=list({c.document_id for c in retrieved_chunks}),
            warnings=warnings,
        )

    # ── Prompt builders ───────────────────────────────────────────────────────

    def _build_system_prompt(self, style_rules: list[str]) -> str:
        prompt = _SYSTEM_BASE
        if style_rules:
            rules_text = "\n".join(f"  - {r}" for r in style_rules)
            prompt += (
                "\n\nOPERATOR STYLE RULES "
                "(learned from past edits — follow these):\n"
                + rules_text + "\n"
            )
        return prompt

    def _build_user_prompt(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        draft_type: str,
    ) -> str:
        instructions = _DRAFT_INSTRUCTIONS.get(
            draft_type, _DRAFT_INSTRUCTIONS["general"]
        )
        evidence_blocks = ""
        for i, chunk in enumerate(chunks, start=1):
            evidence_blocks += (
                f"\n--- EVIDENCE CHUNK {i} ---\n"
                f"Source: {chunk.filename} | Relevance: {chunk.relevance_score:.2f}\n"
                f"{chunk.text}\n"
            )

        return (
            f"DRAFT REQUEST\n"
            f"=============\n"
            f"Query / Instructions: {query}\n\n"
            f"DRAFT TYPE: {draft_type.upper().replace('_', ' ')}\n"
            f"{instructions}\n"
            f"EVIDENCE CHUNKS ({len(chunks)} total):\n"
            f"{evidence_blocks if evidence_blocks else '[No evidence retrieved]'}\n"
            f"---\n"
            f"Using ONLY the evidence above, produce the requested draft.\n"
            f"Mark any missing section [INSUFFICIENT EVIDENCE — REVIEW REQUIRED].\n"
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _make_draft_id(query: str, draft_type: str) -> str:
        h  = hashlib.md5(f"{query}{draft_type}".encode()).hexdigest()[:6]
        ts = str(int(time.time()))[-6:]
        return f"{draft_type}__{h}__{ts}"
