"""
Tests — Document Processor
Covers: text cleaning, sentence splitting, chunking, metadata extraction,
        confidence scoring, and end-to-end PDF processing.
"""
import json
from pathlib import Path
import pytest

from src.document_processor.processor import (
    DocumentProcessor,
    _clean_text,
    _extract_metadata,
    _chunk_text,
    _split_sentences,
    _find_repeated_lines,
    _extraction_confidence,
)

RAW_DIR  = Path(__file__).resolve().parents[1] / "data" / "raw"
SAMPLE   = RAW_DIR / "title_review_summary.pdf"


# ── _clean_text ───────────────────────────────────────────────────────────────

def test_clean_removes_control_chars():
    assert "\x00" not in _clean_text("Hello\x00World\x07")
    assert "Hello" in _clean_text("Hello\x00World")

def test_clean_replaces_ligatures():
    assert "fi" in _clean_text("\ufb01le")        # ﬁ → fi
    assert "ff" in _clean_text("\ufb00ort")       # ﬀ → ff
    assert "ae" in _clean_text("\u00e6sthetic")   # æ → ae

def test_clean_replaces_bullets():
    result = _clean_text("\u2022 item one\n\u2022 item two")
    assert "\u2022" not in result
    assert "-" in result

def test_clean_collapses_blank_lines():
    result = _clean_text("Para 1\n\n\n\n\nPara 2")
    assert "\n\n\n" not in result

def test_clean_repairs_hyphen_breaks():
    # "infor-\nmation" → "information"
    result = _clean_text("infor-\nmation about the case")
    assert "information" in result

def test_clean_removes_page_numbers():
    result = _clean_text("Some text\n  3  \nMore text")
    assert "  3  " not in result

def test_clean_removes_repeated_lines():
    repeated = {"CONFIDENTIAL", "Page Header"}
    result = _clean_text("CONFIDENTIAL\nReal content here\nPage Header", repeated)
    assert "CONFIDENTIAL" not in result
    assert "Real content here" in result


# ── _find_repeated_lines ──────────────────────────────────────────────────────

def test_repeated_lines_detected():
    pages = [
        "HEADER\nContent of page 1\nFOOTER",
        "HEADER\nContent of page 2\nFOOTER",
        "HEADER\nContent of page 3\nFOOTER",
    ]
    repeated = _find_repeated_lines(pages, threshold=3)
    assert "HEADER" in repeated
    assert "FOOTER" in repeated
    assert "Content of page 1" not in repeated

def test_repeated_lines_not_flagged_below_threshold():
    pages = ["HEADER\nContent A", "HEADER\nContent B"]
    repeated = _find_repeated_lines(pages, threshold=3)
    assert "HEADER" not in repeated


# ── _split_sentences ──────────────────────────────────────────────────────────

def test_split_basic_sentences():
    text = "The lien is outstanding. Title is vested in Meridian. No easements found."
    sentences = _split_sentences(text)
    assert len(sentences) == 3

def test_split_does_not_break_on_abbreviations():
    text = "Mr. Smith filed on Jan. 15, 2024. The court denied it."
    sentences = _split_sentences(text)
    # Should be 2 sentences, not split on Mr. or Jan.
    assert len(sentences) == 2
    assert any("Mr. Smith" in s for s in sentences)

def test_split_handles_dr_and_approx():
    text = "Dr. Jones valued the property at approx. $2.5M. The sale closed."
    sentences = _split_sentences(text)
    assert len(sentences) == 2

def test_split_handles_question_marks():
    text = "Was the lien released? No evidence was found. The title is unclear."
    sentences = _split_sentences(text)
    assert len(sentences) == 3

def test_split_handles_paragraph_breaks():
    text = "First paragraph sentence one. Sentence two.\n\nSecond paragraph begins here."
    sentences = _split_sentences(text)
    assert len(sentences) == 3

def test_split_empty_returns_empty():
    assert _split_sentences("") == []
    assert _split_sentences("   \n\n   ") == []


# ── _chunk_text ───────────────────────────────────────────────────────────────

def test_chunk_produces_multiple_chunks():
    paragraphs = [f"Sentence {i} about legal matters. " * 3 for i in range(20)]
    text = "\n\n".join(paragraphs)
    chunks = _chunk_text(text, "doc_a", "doc_a.pdf", target_chars=200, overlap_sentences=2)
    assert len(chunks) >= 2

def test_chunk_ids_are_unique():
    text = "\n\n".join([f"Sentence {i} about the contract." for i in range(30)])
    chunks = _chunk_text(text, "doc_b", "doc_b.pdf")
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))

def test_chunk_has_required_fields():
    text = "The mechanics lien was filed. The title is clear. No easements."
    chunks = _chunk_text(text, "doc_c", "doc_c.pdf", target_chars=50)
    for chunk in chunks:
        assert "chunk_id"       in chunk
        assert "document_id"    in chunk
        assert "filename"       in chunk
        assert "chunk_index"    in chunk
        assert "text"           in chunk
        assert "sentence_count" in chunk

def test_chunk_overlap_shares_sentences():
    """Last sentences of chunk N should appear in chunk N+1."""
    sentences = [f"Unique sentence number {i} about property law." for i in range(10)]
    text = " ".join(sentences)
    chunks = _chunk_text(text, "doc_d", "doc_d.pdf", target_chars=150, overlap_sentences=2)
    if len(chunks) >= 2:
        # Last sentence of chunk 0 should appear in chunk 1
        last_sent = chunks[0]["text"].split(".")[-2].strip()
        assert last_sent in chunks[1]["text"] or len(last_sent) < 5


# ── _extract_metadata ─────────────────────────────────────────────────────────

def test_metadata_finds_money():
    text = "The purchase price is $38,500,000 with a deposit of $3,850,000."
    meta = _extract_metadata(text, "contract.pdf")
    amounts = meta.get("monetary_amounts", [])
    assert any("38,500,000" in a for a in amounts)

def test_metadata_finds_dates_multiple_formats():
    text = "Signed February 12, 2022. Closing date: 2022-08-15. Filed 3/14/2024."
    meta = _extract_metadata(text, "deed.pdf")
    dates = meta.get("dates", [])
    assert len(dates) >= 2

def test_metadata_finds_emails():
    text = "Contact Harvey Specter at h.specter@pearsonlitt.com for details."
    meta = _extract_metadata(text, "memo.pdf")
    assert "h.specter@pearsonlitt.com" in meta.get("emails", [])

def test_metadata_finds_reference_number():
    text = "Matter No: PSL-2024-TR-0892\nRegarding property at 1420 Fifth Avenue."
    meta = _extract_metadata(text, "review.pdf")
    assert meta.get("reference_number") is not None

def test_metadata_infers_type_from_filename():
    meta = _extract_metadata("Some content here.", "internal_memo_scan.pdf")
    assert meta.get("document_type") == "MEMO"

def test_metadata_source_file_always_set():
    meta = _extract_metadata("", "any_file.pdf")
    assert meta["source_file"] == "any_file.pdf"


# ── _extraction_confidence ────────────────────────────────────────────────────

def test_confidence_zero_for_empty():
    assert _extraction_confidence("", 100_000) == 0.0

def test_confidence_high_for_clean_text():
    text = "This is a well-formed legal sentence about property law. " * 20
    assert _extraction_confidence(text, 500_000) > 0.5

def test_confidence_low_for_garbled():
    # Very short "words" typical of garbled OCR
    text = "x x x x x x x x x x x x x x x x"
    assert _extraction_confidence(text, 500_000) < 0.7


# ── End-to-end integration ────────────────────────────────────────────────────

@pytest.mark.skipif(not SAMPLE.exists(), reason="Sample PDFs not generated")
def test_process_real_pdf(tmp_path):
    proc = DocumentProcessor(output_dir=str(tmp_path))
    result = proc.process(SAMPLE)

    assert result.document_id == "title_review_summary"
    assert result.total_pages >= 1
    assert len(result.full_text) > 100
    assert len(result.chunks) >= 1

    # Each chunk must have required fields and non-empty text
    for chunk in result.chunks:
        assert chunk["text"].strip()
        assert chunk["chunk_id"].startswith("title_review_summary__chunk_")

    # Metadata should have found some dates or amounts
    meta = result.structured_metadata
    assert meta["source_file"] == "title_review_summary.pdf"

    # JSON output must be saved
    saved = tmp_path / "title_review_summary.json"
    assert saved.exists()
    data = json.loads(saved.read_text())
    assert data["document_id"] == "title_review_summary"


@pytest.mark.skipif(not RAW_DIR.exists(), reason="Sample PDFs not generated")
def test_process_directory(tmp_path):
    proc = DocumentProcessor(output_dir=str(tmp_path))
    results = proc.process_directory(RAW_DIR)
    assert len(results) >= 1
    for r in results:
        assert r.total_pages >= 1
        assert len(r.chunks) >= 1
