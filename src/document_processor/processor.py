"""
Document Processor Module
=========================
Ingests messy legal PDFs and produces clean, structured, chunked output.

Pipeline per document
---------------------
  1. Text extraction  — PyMuPDF direct extraction (fast, accurate on digital PDFs)
  2. OCR fallback     — Tesseract if a page yields fewer than OCR_THRESHOLD chars
                        (catches scanned pages, image-only PDFs, handwritten notes)
  3. Text cleaning    — generic cleaning that works on ANY document, not just our samples:
                          - Unicode normalisation (NFKD)
                          - Ligature replacement (ﬁ fi, ﬀ ff, etc.)
                          - Control-character removal
                          - Hyphenation repair (broken words across lines)
                          - Header/footer repetition removal (same line ≥3 pages)
                          - Page-number line removal
                          - Excess whitespace collapse
  4. Metadata         — generic regex patterns that extract common legal fields
                        from ANY document (dates, money, references, parties, etc.)
  5. Chunking         — sentence-aware sliding window:
                          - Split on sentence boundaries first (period/question/exclamation
                            followed by whitespace + capital)
                          - Accumulate sentences until chunk reaches target size
                          - Overlap: carry the last N sentences into the next chunk
                          - This keeps each chunk semantically focused, which
                            dramatically improves retrieval precision over coarse
                            paragraph chunking

Why sentence-level chunking?
  A 512-char paragraph chunk can contain 4-5 unrelated clauses. When you embed
  it as a single vector the embedding averages across all those meanings, making
  retrieval imprecise. A sentence-level chunk (50-150 chars) captures one idea,
  so its embedding is sharp and retrieval is accurate.
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF

from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ── OCR availability ──────────────────────────────────────────────────────────
#
# TWO things must both be present for OCR to work:
#   1. pytesseract Python package  — installed via: pip install pytesseract
#   2. Tesseract executable        — installed on the OS, NOT via pip
#
# Windows : https://github.com/UB-Mannheim/tesseract/wiki
#            After installing, add to PATH (e.g. C:\Program Files\Tesseract-OCR)
#            OR uncomment and set the line below:
#            pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# Ubuntu  : sudo apt-get install tesseract-ocr
# macOS   : brew install tesseract
#
# If Tesseract is not found, the system falls back to direct PyMuPDF extraction.
# Digital PDFs process fine without Tesseract. Only image-based/scanned PDFs need it.
#
try:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    from PIL import Image
    import io
    # Probe for the Tesseract executable at startup — fail loudly here
    # rather than silently mid-processing when a scanned page is encountered.
    pytesseract.get_tesseract_version()
    OCR_AVAILABLE = True
except ImportError:
    pytesseract = None
    OCR_AVAILABLE = False
    logger.warning(
        "pytesseract or Pillow not installed. "
        "OCR disabled — digital PDFs still work fine."
    )
except Exception:
    # Catches TesseractNotFoundError and any other executable issues
    OCR_AVAILABLE = False
    logger.warning(
        "Tesseract executable not found. OCR disabled.\n"
        "  Windows: https://github.com/UB-Mannheim/tesseract/wiki\n"
        "           Add install folder to PATH, or set tesseract_cmd in processor.py\n"
        "  Ubuntu : sudo apt-get install tesseract-ocr\n"
        "  macOS  : brew install tesseract\n"
        "  Digital PDFs will still process correctly without Tesseract."
    )


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class PageResult:
    page_number: int
    raw_text: str
    cleaned_text: str
    extraction_method: str   # "direct" | "ocr" | "direct_fallback"
    confidence: float        # 0.0 – 1.0 heuristic
    char_count: int = 0

    def __post_init__(self):
        self.char_count = len(self.cleaned_text)


@dataclass
class DocumentResult:
    document_id: str
    filename: str
    file_path: str
    total_pages: int
    pages: list[PageResult] = field(default_factory=list)
    full_text: str = ""
    structured_metadata: dict = field(default_factory=dict)
    chunks: list[dict] = field(default_factory=list)
    processing_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        for p in d["pages"]:
            p.pop("raw_text", None)  # keep saved JSON lean
        return d


# ══════════════════════════════════════════════════════════════════════════════
#  TEXT CLEANING
#  These functions are fully generic — they make no assumptions about the
#  content and work on any PDF, legal or otherwise.
# ══════════════════════════════════════════════════════════════════════════════

# All known Unicode ligatures → ASCII equivalents
_LIGATURES: dict[str, str] = {
    "\ufb00": "ff",  "\ufb01": "fi",  "\ufb02": "fl",
    "\ufb03": "ffi", "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st",
    "\u0132": "IJ",  "\u0133": "ij",  "\u01f6": "Hv", "\u0195": "hv",
    "\u00e6": "ae",  "\u00c6": "AE",  "\u0153": "oe", "\u0152": "OE",
    "\u00df": "ss",
}

# Bullet / special characters → plain text
_BULLETS: dict[str, str] = {
    "\u2022": "-", "\u2023": "-", "\u25e6": "-", "\u2043": "-",
    "\u2219": "-", "\u25aa": "-", "\u25cf": "-", "\u00b7": "-",
    "\u2013": "-", "\u2014": "-", "\u2212": "-",   # en/em dash → hyphen
    "\u2018": "'", "\u2019": "'", "\u201c": '"',   # smart quotes
    "\u201d": '"', "\u00a0": " ",                  # non-breaking space
}

# Pattern: a word broken across a line with a hyphen
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")

# Pattern: a lone page number line (e.g. "  3  " or "Page 3 of 10")
_PAGE_NUM = re.compile(
    r"^\s*(?:Page\s+)?\d+(?:\s+of\s+\d+)?\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def _clean_text(text: str, repeated_lines: Optional[set[str]] = None) -> str:
    """
    Generic text cleaning pipeline.

    Steps (in order):
      1. Unicode NFKD normalisation  — decomposes composed characters
      2. Ligature replacement         — ﬁ→fi, ﬀ→ff, æ→ae, etc.
      3. Bullet/special char mapping  — bullets→-, em-dash→-, smart quotes→"
      4. Control char removal         — strips \x00-\x1f except \n \t
      5. Hyphenation repair           — joins word-\n-word back into one word
      6. Page number removal          — strips standalone "3" or "Page 3 of 10"
      7. Repeated-line removal        — removes headers/footers seen on 3+ pages
      8. Whitespace normalisation     — collapses multiple spaces, trims blanks

    Args:
        text:           Raw extracted text from one page.
        repeated_lines: Set of lines that appear on 3+ pages (headers/footers).
                        Built by the processor across all pages.
    """
    # 1. NFKD normalisation
    text = unicodedata.normalize("NFKD", text)

    # 2. Ligature replacement
    for lig, rep in _LIGATURES.items():
        text = text.replace(lig, rep)

    # 3. Bullet / special chars
    for ch, rep in _BULLETS.items():
        text = text.replace(ch, rep)

    # 4. Control chars (keep \n = \x0a, \t = \x09)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # 5. Repair hyphen line-breaks: "infor-\nmation" → "information"
    text = _HYPHEN_BREAK.sub(r"\1\2", text)

    # 6. Remove page-number lines
    text = _PAGE_NUM.sub("", text)

    # 7. Remove repeated header/footer lines
    if repeated_lines:
        lines = text.splitlines()
        lines = [ln for ln in lines if ln.strip() not in repeated_lines]
        text = "\n".join(lines)

    # 8. Whitespace normalisation
    lines = text.splitlines()
    cleaned: list[str] = []
    prev_blank = False
    for ln in lines:
        ln = re.sub(r"[ \t]{2,}", " ", ln)   # collapse inline spaces
        is_blank = not ln.strip()
        if is_blank and prev_blank:
            continue                           # max one consecutive blank line
        cleaned.append(ln)
        prev_blank = is_blank

    return "\n".join(cleaned).strip()


def _find_repeated_lines(pages_raw: list[str], threshold: int = 3) -> set[str]:
    """
    Identify lines that appear on >= threshold pages.
    These are almost always headers, footers, or page stamps that
    add noise to retrieval. Generic — works on any document.
    """
    line_page_counts: Counter = Counter()
    for page_text in pages_raw:
        seen_this_page: set[str] = set()
        for ln in page_text.splitlines():
            stripped = ln.strip()
            if stripped and stripped not in seen_this_page:
                line_page_counts[stripped] += 1
                seen_this_page.add(stripped)
    return {ln for ln, count in line_page_counts.items() if count >= threshold}


def _extraction_confidence(text: str, page_area: float) -> float:
    """
    Heuristic quality score for extracted text (0.0 – 1.0).

    Combines:
      - Printable-character ratio (low ratio = garbled OCR output)
      - Word density (low density = sparse/fragmented extraction)
    """
    if not text:
        return 0.0
    words = text.split()
    if not words:
        return 0.0
    printable = sum(1 for c in text if c.isprintable() and c not in " \n\t")
    total_chars = max(len(text), 1)
    char_ratio = printable / total_chars
    # Average word length: garbled OCR tends to produce very short "words"
    avg_word_len = sum(len(w) for w in words) / len(words)
    word_score = min(avg_word_len / 5.0, 1.0)  # ideal avg word ~5 chars
    return round(min(char_ratio * 0.6 + word_score * 0.4, 1.0), 3)


# ══════════════════════════════════════════════════════════════════════════════
#  METADATA EXTRACTION
#  Generic regex patterns that extract common legal/business fields.
#  These are NOT tuned to our sample docs — they match standard legal formats.
# ══════════════════════════════════════════════════════════════════════════════

_META_PATTERNS: dict[str, str] = {
    # Reference numbers: "Matter No: ABC-123", "File Ref: XYZ/2024", "Ref: PSL-001"
    "reference_number": (
        r"(?:Matter\s+No\.?|File\s+Ref(?:erence)?|Reference|Ref|Case\s+No\.?|Docket)"
        r"\s*[:\-]?\s*([A-Z0-9][A-Z0-9\-/\.]{2,30})"
    ),
    # Dates in multiple formats
    "dates": (
        r"\b(\d{1,2}[\s\-/\.]\w{3,9}[\s\-/\.]\d{4}"   # 12 March 2024 / 12-Mar-2024
        r"|\w{3,9}\s+\d{1,2},?\s+\d{4}"                # March 12, 2024
        r"|\d{4}-\d{2}-\d{2}"                           # 2024-03-12
        r"|\d{1,2}/\d{1,2}/\d{4})\b"                   # 12/03/2024
    ),
    # Money: $1,234.56 or USD 1,234 or £1,234
    "monetary_amounts": (
        r"(?:USD|GBP|EUR|£|\$)\s?[\d,]+(?:\.\d{2})?"
        r"|[\d,]+(?:\.\d{2})?\s?(?:USD|GBP|EUR)"
    ),
    # Parties: lines starting with TO:, FROM:, between X and Y, Plaintiff/Defendant
    "parties": (
        r"(?:TO\s*:|FROM\s*:|between\s+|Plaintiff[:\s]+|Defendant[:\s]+|Party[:\s]+)"
        r"(.{5,80}?)(?:\n|;|,\s*(?:and|a\s+))"
    ),
    # Document type from first 10 lines
    "document_type": (
        r"^(?:MEMORANDUM|NOTICE|AGREEMENT|CONTRACT|DEED|ORDER|SUMMARY|REPORT"
        r"|LETTER|PETITION|MOTION|AFFIDAVIT|DECLARATION|COMPLAINT|SUBPOENA"
        r"|WARRANT|JUDGMENT|OPINION|BRIEF|LEASE|LICENSE|AMENDMENT|ADDENDUM)\b"
    ),
    # Email addresses (useful for party identification)
    "emails": r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
    # Phone numbers (loose — various formats)
    # Matches international (+880 1640423606, +44 20 7946 0958) and
    # US formats ((212) 555-0100, 212-555-0100, 2125550100).
    # The old US-only pattern \d{3}-\d{3}-\d{4} failed on international numbers.
    "phone_numbers": r"\+?(?:\(?\d{1,4}\)?[\s\-\.]?)(?:\d{2,4}[\s\-\.]?){2,4}\d{2,4}",  # international + US
}


def _extract_metadata(full_text: str, filename: str) -> dict:
    """
    Extract structured fields from document text using generic patterns.

    Works on ANY legal/business document — not tied to our sample data.
    """
    metadata: dict = {"source_file": filename}

    # Multi-value fields (collect all occurrences, deduplicate)
    multi_value_fields = {"dates", "monetary_amounts", "emails", "phone_numbers"}

    for key, pattern in _META_PATTERNS.items():
        flags = re.IGNORECASE
        if key == "document_type":
            flags |= re.MULTILINE
        matches = re.findall(pattern, full_text, flags)
        # Flatten tuples (from groups)
        flat = [m if isinstance(m, str) else m[0] for m in matches]
        flat = [m.strip() for m in flat if m.strip()]
        if not flat:
            continue
        if key in multi_value_fields:
            metadata[key] = list(dict.fromkeys(flat))[:10]  # deduplicated, max 10
        else:
            metadata[key] = flat[0]

    # Derive document type from filename if not found in text
    if not metadata.get("document_type"):
        stem = Path(filename).stem.lower().replace("_", " ").replace("-", " ")
        for kw in ("memo", "notice", "contract", "agreement", "summary",
                   "review", "notes", "deed", "order", "letter", "lease"):
            if kw in stem:
                metadata["document_type"] = kw.upper()
                break

    return metadata


# ══════════════════════════════════════════════════════════════════════════════
#  SENTENCE-AWARE CHUNKING
#
#  Why sentences instead of paragraphs?
#  ─────────────────────────────────────
#  Paragraph chunking puts multiple unrelated clauses in one vector.
#  The embedding averages across all of them, making retrieval imprecise.
#
#  Sentence chunking keeps each chunk focused on one idea, so its embedding
#  is sharp. We then group sentences into chunks of ~TARGET_CHARS characters
#  with an overlap of OVERLAP_SENTENCES sentences so context isn't lost at
#  chunk boundaries.
#
#  Example with target=300 chars, overlap=2 sentences:
#    Chunk 0: S1 S2 S3 S4        (300 chars)
#    Chunk 1: S3 S4 S5 S6 S7     (300 chars, starts with last 2 of chunk 0)
#    Chunk 2: S6 S7 S8 S9        (300 chars)
# ══════════════════════════════════════════════════════════════════════════════

# Common abbreviations that should NOT be treated as sentence endings
_ABBREVS = frozenset({
    "mr", "mrs", "ms", "dr", "jr", "sr", "prof", "rev", "lt", "sgt",
    "vs", "etc", "no", "vol", "pg", "pp", "dept", "est", "approx",
    "inc", "ltd", "llc", "llp", "corp", "co", "st", "ave", "blvd",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct",
    "nov", "dec", "sec", "art", "fig", "ref", "para", "cl",
})

# Simple sentence splitter — splits on ./?/! followed by space+capital
# We fix false positives by checking for known abbreviations afterward
_SENT_BOUNDARY = re.compile(r"([.!?])([\s]+)([A-Z])")


def _split_sentences(text: str) -> list[str]:
    """
    Split text into sentences, handling common legal abbreviations.

    Strategy:
      1. Split on paragraph boundaries (blank lines) first
      2. Within each paragraph, split on ./?/! + space + Capital
      3. Re-join any split that was caused by a known abbreviation

    Returns a flat list of sentence strings (non-empty).
    """
    raw_sentences: list[str] = []

    for paragraph in re.split(r"\n{2,}", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue

        # Insert a sentinel at each potential sentence boundary
        # then split on the sentinel
        marked = _SENT_BOUNDARY.sub(r"\1\2<<<SPLIT>>>\3", paragraph)
        parts = [p.strip() for p in marked.split("<<<SPLIT>>>") if p.strip()]

        # Re-join parts where the split was a false positive (abbreviation)
        merged: list[str] = []
        for part in parts:
            if merged:
                # Check if the previous part ends with a known abbreviation
                prev_words = merged[-1].rstrip(".").split()
                last_word = prev_words[-1].lower().rstrip(".") if prev_words else ""
                if last_word in _ABBREVS:
                    merged[-1] = merged[-1] + " " + part
                    continue
                # Also skip if prev ends with a single capital letter (initial)
                if len(prev_words) > 0 and len(prev_words[-1]) == 1:
                    merged[-1] = merged[-1] + " " + part
                    continue
            merged.append(part)

        raw_sentences.extend(merged)

    return [s for s in raw_sentences if s]


def _chunk_text(
    full_text: str,
    doc_id: str,
    filename: str,
    target_chars: int = settings.CHUNK_SIZE,
    overlap_sentences: int = 2,
) -> list[dict]:
    """
    Sentence-aware sliding-window chunker.

    Groups sentences into chunks of approximately `target_chars` characters.
    Overlaps by `overlap_sentences` sentences between consecutive chunks so
    context is preserved across chunk boundaries.

    Each chunk dict contains:
        chunk_id       — unique identifier (doc_id__chunk_N)
        document_id    — parent document ID
        filename       — source filename
        chunk_index    — sequential index within document
        text           — the chunk text
        sentence_count — number of sentences in this chunk
    """
    sentences = _split_sentences(full_text)
    if not sentences:
        return []

    chunks: list[dict] = []
    chunk_index = 0
    i = 0

    while i < len(sentences):
        buffer: list[str] = []
        char_count = 0

        # Accumulate sentences until we hit the target size
        j = i
        while j < len(sentences):
            s = sentences[j]
            if char_count + len(s) > target_chars and buffer:
                break
            buffer.append(s)
            char_count += len(s) + 1  # +1 for space
            j += 1

        if not buffer:
            # Single sentence longer than target — include it alone
            buffer = [sentences[i]]
            j = i + 1

        chunk_text = " ".join(buffer).strip()
        chunks.append({
            "chunk_id":       f"{doc_id}__chunk_{chunk_index}",
            "document_id":    doc_id,
            "filename":       filename,
            "chunk_index":    chunk_index,
            "text":           chunk_text,
            "sentence_count": len(buffer),
        })
        chunk_index += 1

        # Advance by (buffer_size - overlap) sentences
        advance = max(1, len(buffer) - overlap_sentences)
        i += advance

    return chunks


# ══════════════════════════════════════════════════════════════════════════════
#  OCR
# ══════════════════════════════════════════════════════════════════════════════

def _ocr_page(page: fitz.Page) -> str:
    """
    Render a PDF page as a PNG image and run Tesseract OCR on it.

    Uses 2× zoom for better character recognition on low-resolution scans.
    Tesseract config:
      --oem 3   = LSTM neural network engine (most accurate)
      --psm 6   = assume uniform block of text (good for legal pages)
    """
    if not OCR_AVAILABLE:
        return ""
    try:
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img_bytes = pix.tobytes("png")
        img = Image.open(io.BytesIO(img_bytes))
        return pytesseract.image_to_string(img, config="--oem 3 --psm 6")
    except Exception as exc:
        logger.warning(f"OCR failed on page: {exc}")
        return ""   # fall back to empty — direct extraction stays as-is


# ══════════════════════════════════════════════════════════════════════════════
#  CORE PROCESSOR
# ══════════════════════════════════════════════════════════════════════════════

class DocumentProcessor:
    """
    Processes a PDF document end-to-end.

    Accepts any PDF — digital, scanned, noisy, or mixed.
    Returns a DocumentResult containing:
      - Per-page extraction results (method, confidence, cleaned text)
      - Full document text (all pages joined)
      - Structured metadata (dates, amounts, references, parties, type)
      - Sentence-level chunks ready for FAISS indexing

    Usage:
        processor = DocumentProcessor()
        result = processor.process("path/to/document.pdf")
        # result.chunks  → list of dicts, ready to index
        # result.full_text → clean full text for reading
        # result.structured_metadata → extracted fields
    """

    # Pages with fewer than this many chars trigger OCR
    OCR_THRESHOLD = 50

    def __init__(self, output_dir: Optional[str] = None):
        self.output_dir = Path(output_dir or settings.PROCESSED_DIR)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def process(self, file_path: str | Path) -> DocumentResult:
        """Process a single PDF. Returns DocumentResult."""
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")

        doc_id = re.sub(r"[^a-z0-9]", "_", file_path.stem.lower())
        logger.info(f"Processing: {file_path.name} (id={doc_id})")

        result = DocumentResult(
            document_id=doc_id,
            filename=file_path.name,
            file_path=str(file_path),
            total_pages=0,
        )

        try:
            # Pass 1: extract raw text from all pages
            raw_pages = self._extract_raw(file_path, result)

            # Identify header/footer lines (appear on 3+ pages) — generic heuristic
            repeated = _find_repeated_lines(
                [r["raw"] for r in raw_pages],
                threshold=max(3, len(raw_pages) // 2),
            )
            if repeated:
                result.processing_notes.append(
                    f"Removed {len(repeated)} repeated header/footer line(s)"
                )

            # Pass 2: clean each page's text
            page_results: list[PageResult] = []
            for rp in raw_pages:
                cleaned = _clean_text(rp["raw"], repeated_lines=repeated)
                conf = _extraction_confidence(cleaned, rp["area"])
                page_results.append(PageResult(
                    page_number=rp["page_num"],
                    raw_text=rp["raw"],
                    cleaned_text=cleaned,
                    extraction_method=rp["method"],
                    confidence=conf,
                ))

            result.pages = page_results
            result.total_pages = len(page_results)
            result.full_text = "\n\n".join(
                p.cleaned_text for p in page_results if p.cleaned_text
            )
            result.structured_metadata = _extract_metadata(result.full_text, file_path.name)
            result.chunks = _chunk_text(result.full_text, doc_id, file_path.name)

            logger.info(
                f"Done: {file_path.name} | pages={result.total_pages} "
                f"chunks={len(result.chunks)} chars={len(result.full_text)}"
            )
            self._save_result(result)

        except Exception as exc:
            logger.error(f"Failed: {file_path.name} — {exc}", exc_info=True)
            result.processing_notes.append(f"ERROR: {exc}")

        return result

    def process_directory(self, directory: str | Path) -> list[DocumentResult]:
        """Process all PDFs in a directory. Returns list of DocumentResults."""
        directory = Path(directory)
        pdfs = sorted(directory.glob("*.pdf"))
        logger.info(f"Found {len(pdfs)} PDF(s) in {directory}")
        return [self.process(p) for p in pdfs]

    # ── Private helpers ───────────────────────────────────────────────────────

    def _extract_raw(
        self, file_path: Path, result: DocumentResult
    ) -> list[dict]:
        """
        Extract raw text from all pages.
        Returns list of dicts: {page_num, raw, method, area}
        """
        raw_pages = []
        with fitz.open(str(file_path)) as doc:
            for page_num, page in enumerate(doc, start=1):
                area = page.rect.width * page.rect.height
                raw = page.get_text("text")

                if len(raw.strip()) >= self.OCR_THRESHOLD:
                    method = "direct"
                    text = raw
                else:
                    result.processing_notes.append(
                        f"Page {page_num}: only {len(raw.strip())} chars — trying OCR"
                    )
                    ocr_text = _ocr_page(page)
                    if len(ocr_text.strip()) > len(raw.strip()):
                        method = "ocr"
                        text = ocr_text
                    else:
                        method = "direct_fallback"
                        text = raw

                raw_pages.append({
                    "page_num": page_num,
                    "raw": text,
                    "method": method,
                    "area": area,
                })
        return raw_pages

    def _save_result(self, result: DocumentResult) -> None:
        """Save processing result as JSON for inspection."""
        out = self.output_dir / f"{result.document_id}.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)
        logger.debug(f"Saved: {out}")