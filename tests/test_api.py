"""
Tests — FastAPI Endpoints
Uses FastAPI TestClient with mocked singletons.
"""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

# We patch the heavy singletons before importing the app
with (
    patch("src.api.app.get_retrieval"),
    patch("src.api.app.get_improvement"),
    patch("src.api.app.get_generator"),
    patch("src.api.app.get_processor"),
):
    from src.api.app import app

client = TestClient(app)

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


# ── Health ────────────────────────────────────────────────────────────────────

def test_health_endpoint():
    with (
        patch("src.api.app.get_retrieval") as mock_ret,
        patch("src.api.app.get_improvement") as mock_imp,
    ):
        mock_ret.return_value.collection_stats.return_value = {
            "total_chunks": 42, "collection_name": "test", "embedding_model": "m", "documents": []
        }
        mock_imp.return_value.get_improvement_stats.return_value = {
            "total_edits_captured": 3,
            "active_style_rules": 5,
            "total_rule_usages": 10,
            "edits_by_draft_type": {},
        }
        resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "index_stats" in data


# ── Draft types ───────────────────────────────────────────────────────────────

def test_draft_types_endpoint():
    resp = client.get("/draft-types")
    assert resp.status_code == 200
    data = resp.json()
    assert "draft_types" in data
    assert "general" in data["draft_types"]


# ── Document upload ───────────────────────────────────────────────────────────

@pytest.mark.skipif(not RAW_DIR.exists(), reason="Sample PDFs not generated")
def test_upload_document():
    sample = RAW_DIR / "title_review_summary.pdf"
    mock_result = MagicMock()
    mock_result.document_id = "title_review_summary"
    mock_result.filename = "title_review_summary.pdf"
    mock_result.total_pages = 1
    mock_result.chunks = [{"chunk_id": "c1"}, {"chunk_id": "c2"}]
    mock_result.full_text = "A" * 500
    mock_result.pages = [MagicMock(extraction_method="direct")]
    mock_result.structured_metadata = {"source_file": "title_review_summary.pdf"}
    mock_result.processing_notes = []

    with (
        patch("src.api.app.get_processor") as mock_proc,
        patch("src.api.app.get_retrieval") as mock_ret,
    ):
        mock_proc.return_value.process.return_value = mock_result
        mock_ret.return_value.index_document.return_value = 2

        with open(sample, "rb") as f:
            resp = client.post(
                "/documents/upload",
                files={"file": ("title_review_summary.pdf", f, "application/pdf")},
            )

    assert resp.status_code == 200
    data = resp.json()
    assert data["document_id"] == "title_review_summary"
    assert data["total_chunks"] == 2


def test_upload_non_pdf_rejected():
    resp = client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"some text", "text/plain")},
    )
    assert resp.status_code == 400


# ── Retrieval ─────────────────────────────────────────────────────────────────

def test_retrieve_endpoint():
    mock_chunk = MagicMock()
    mock_chunk.chunk_id = "doc__chunk_0"
    mock_chunk.document_id = "doc"
    mock_chunk.filename = "doc.pdf"
    mock_chunk.text = "Relevant legal text here."
    mock_chunk.chunk_index = 0
    mock_chunk.relevance_score = 0.87

    with patch("src.api.app.get_retrieval") as mock_ret:
        mock_ret.return_value.retrieve.return_value = [mock_chunk]
        resp = client.post(
            "/retrieve",
            json={"query": "What liens are outstanding?", "top_k": 3},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["total_found"] == 1
    assert data["chunks"][0]["relevance_score"] == 0.87


# ── Draft generation ──────────────────────────────────────────────────────────

def test_generate_draft_endpoint():
    mock_chunk = MagicMock()
    mock_chunk.chunk_id = "c1"
    mock_chunk.document_id = "doc1"
    mock_chunk.filename = "contract.pdf"
    mock_chunk.text = "Force majeure clause content."
    mock_chunk.chunk_index = 0
    mock_chunk.relevance_score = 0.9

    mock_draft = MagicMock()
    mock_draft.draft_id = "general__abc123__999999"
    mock_draft.draft_type = "general"
    mock_draft.query = "Summarise key facts"
    mock_draft.draft_text = "DRAFT: Key facts summarised here."
    mock_draft.evidence_chunks = [
        {"chunk_id": "c1", "filename": "contract.pdf", "relevance_score": 0.9, "snippet": "Force..."}
    ]
    mock_draft.style_rules_applied = []
    mock_draft.document_ids = ["doc1"]
    mock_draft.model_used = "llama-3.3-70b-versatile"
    mock_draft.warnings = []
    mock_draft.to_dict.return_value = {
        "draft_id": mock_draft.draft_id,
        "draft_type": mock_draft.draft_type,
        "query": mock_draft.query,
        "draft_text": mock_draft.draft_text,
        "evidence_chunks": mock_draft.evidence_chunks,
        "style_rules_applied": [],
        "document_ids": ["doc1"],
        "model_used": mock_draft.model_used,
        "warnings": [],
    }

    with (
        patch("src.api.app.get_retrieval") as mock_ret,
        patch("src.api.app.get_generator") as mock_gen,
        patch("src.api.app.get_improvement") as mock_imp,
    ):
        mock_ret.return_value.retrieve.return_value = [mock_chunk]
        mock_gen.return_value.generate.return_value = mock_draft
        mock_imp.return_value.get_active_rules.return_value = []
        mock_imp.return_value.record_rule_usage.return_value = None

        resp = client.post(
            "/drafts/generate",
            json={"query": "Summarise key facts", "draft_type": "general"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["draft_id"] == mock_draft.draft_id
    assert "DRAFT" in data["draft_text"]


# ── Improvement loop ──────────────────────────────────────────────────────────

def test_capture_edit_endpoint():
    mock_edit = MagicMock()
    mock_edit.edit_id = "edit_abc"
    mock_edit.diff_summary = "ADDED:\n  + New section"

    with patch("src.api.app.get_improvement") as mock_imp:
        mock_imp.return_value.get_active_rules.side_effect = [[], ["Rule 1"]]
        mock_imp.return_value.capture_edit.return_value = mock_edit

        resp = client.post(
            "/improvement/edit",
            json={
                "draft_id": "draft_001",
                "draft_type": "general",
                "original_text": "Original draft text here. " * 10,
                "edited_text": "Edited draft text with changes. " * 10,
                "operator_note": "Added recommendation section",
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["edit_id"] == "edit_abc"
    assert "rules_extracted" in data


def test_list_rules_endpoint():
    with patch("src.api.app.get_improvement") as mock_imp:
        mock_imp.return_value.list_rules.return_value = [
            {
                "rule_id": "r1",
                "draft_type": "general",
                "rule_text": "Always number encumbrances.",
                "confidence": 1.0,
                "active": 1,
                "source_edit_ids": ["e1"],
            }
        ]
        resp = client.get("/improvement/rules")

    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["rule_id"] == "r1"


def test_improvement_stats_endpoint():
    with patch("src.api.app.get_improvement") as mock_imp:
        mock_imp.return_value.get_improvement_stats.return_value = {
            "total_edits_captured": 5,
            "active_style_rules": 3,
            "total_rule_usages": 12,
            "edits_by_draft_type": {"general": 3, "internal_memo": 2},
        }
        resp = client.get("/improvement/stats")

    assert resp.status_code == 200
    data = resp.json()
    assert data["total_edits_captured"] == 5
    assert data["active_style_rules"] == 3
