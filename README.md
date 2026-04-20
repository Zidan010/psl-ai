# PSL AI — Legal Document System

An internal workflow for Pearson Specter Litt that processes messy legal PDFs, retrieves grounded evidence, generates structured legal drafts, and learns from operator edits to improve over time.

---

## What it does

1. **Document Processing** — upload any PDF (digital, scanned, noisy, handwritten); the system extracts text with OCR fallback, cleans it, and splits it into sentence-level chunks ready for search
2. **Grounded Retrieval** — search across all indexed documents using a three-stage pipeline (semantic search + keyword matching + diversity filtering); every result shows exactly which document and passage it came from
3. **Draft Generation** — generate structured legal documents (memos, case summaries, title reviews, checklists, notices) using only evidence retrieved from your documents — the model cannot invent facts
4. **Improvement from Edits** — edit a generated draft, submit both versions, and the system learns your style preferences and applies them automatically to all future drafts of the same type

---

## Requirements

- Python 3.10+
- A [Groq API key](https://console.groq.com) (free tier available)
- Tesseract OCR — **required for scanned or image-based PDFs** (see installation below)

> If you only upload regular digital PDFs (not scanned), you can skip Tesseract entirely.
> The system will process digital PDFs perfectly without it.

---

## Setup

```bash
# 1. Clone the repo
git clone <repo-url>
cd psl-ai

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Set your API key
cp .env.example .env
# Open .env and set: GROQ_API_KEY=your_key_here

# 4. Generate the sample legal documents
python scripts/generate_samples.py

# 5. Start the server
python main.py
```

The server runs at `http://localhost:8000`.
Interactive API docs are at `http://localhost:8000/docs`.

---

## Tesseract OCR Setup

Tesseract is a **separate program** that must be installed on your operating system.
`pip install pytesseract` (in requirements.txt) only installs the Python wrapper that talks to Tesseract —
it does not install Tesseract itself. You need both.

### Windows

1. Download the Tesseract installer from:
   **https://github.com/UB-Mannheim/tesseract/wiki**
   (download the `.exe` file under "The latest installers are")

2. Run the installer. Default install path is:
   `C:\Program Files\Tesseract-OCR\`

3. Add Tesseract to your PATH:
   - Search "Environment Variables" in Windows Start menu
   - Click "Environment Variables"
   - Under "System variables", find `Path`, click Edit
   - Click New and add: `C:\Program Files\Tesseract-OCR`
   - Click OK on all dialogs
   - Restart your terminal

4. Verify it works:
   ```bash
   tesseract --version
   ```

**Alternative (no PATH change needed):** Edit `src/document_processor/processor.py` and
uncomment/add this line at the top of the file:
```python
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
```

### Ubuntu / Debian
```bash
sudo apt-get install tesseract-ocr
```

### macOS
```bash
brew install tesseract
```

### Verify installation
```bash
tesseract --version
# Should output something like: tesseract 5.3.x
```

> **Note:** If Tesseract is not installed, the system will log a warning and disable OCR automatically.
> Digital PDFs (not scanned) will still be processed correctly — only scanned/image-based pages need Tesseract.

---

## Environment Variables

All settings live in `.env`. Only one is required:

| Variable | Required | Default | Description |
|---|---|---|---|
| `GROQ_API_KEY` | **Yes** | — | Your Groq API key |
| `GROQ_MODEL` | No | `llama-3.3-70b-versatile` | Model used for draft generation and rule extraction |
| `EMBEDDING_MODEL` | No | `all-MiniLM-L6-v2` | Sentence-transformers model for semantic search |
| `FAISS_INDEX_DIR` | No | `./data/faiss_index` | Where the vector index is stored |
| `DATA_DIR` | No | `./data` | Root data directory |
| `LOG_LEVEL` | No | `INFO` | Logging verbosity |

---

## Project Structure

```
psl-ai/
├── main.py                          ← start the server
├── requirements.txt
├── .env.example
│
├── src/
│   ├── document_processor/
│   │   └── processor.py             ← PDF extraction, OCR, cleaning, chunking
│   ├── retrieval/
│   │   └── engine.py                ← FAISS + BM25 + MMR retrieval pipeline
│   ├── draft_generator/
│   │   └── generator.py             ← grounded draft generation via Groq
│   ├── improvement/
│   │   └── loop.py                  ← edit capture, rule learning, rule injection
│   ├── api/
│   │   ├── app.py                   ← all FastAPI endpoints
│   │   └── schemas.py               ← request/response models
│   └── utils/
│       ├── config.py                ← settings
│       └── logger.py                ← logging setup
│
├── scripts/
│   └── generate_samples.py          ← creates 6 sample legal PDFs
│
├── tests/                           ← 80 tests across 4 modules
│
├── data/
│   ├── raw/                         ← input PDFs go here
│   ├── processed/                   ← extracted text saved as JSON
│   ├── faiss_index/                 ← vector index (index.faiss + metadata.json)
│   ├── edits.json                   ← operator edit history
│   └── rules.json                   ← learned style rules
│
└── docs/
    ├── ARCHITECTURE.md
    └── EVALUATION.md
```

---

## How to use it

### Step 1 — Index your documents

Upload a single PDF:
```bash
curl -X POST http://localhost:8000/documents/upload \
  -F "file=@your_document.pdf"
```

Or bulk-index the sample dataset:
```bash
curl -X POST http://localhost:8000/documents/process-directory \
  -F "directory=./data/raw"
```

Check what got indexed:
```bash
curl http://localhost:8000/documents
```

---

### Step 2 — Search your documents (Retrieval)

Before generating a draft, you can inspect what evidence the system can find. This searches your indexed documents and returns the most relevant passages for any query.

**Input fields:**

| Field | Required | Description |
|---|---|---|
| `query` | Yes | Your search question in plain English |
| `top_k` | No (default: 5) | How many results to return (1–20) |
| `document_ids` | No | Restrict search to specific documents by their ID |

**Basic search across all documents:**
```bash
curl -X POST http://localhost:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{
    "query": "outstanding liens and encumbrances on the property",
    "top_k": 5
  }'
```

**Search within a specific document:**
```bash
curl -X POST http://localhost:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{
    "query": "force majeure clause written notice",
    "top_k": 3,
    "document_ids": ["contract_excerpt"]
  }'
```

The response shows ranked passages, each with `text` (the actual passage), `filename` (source document), and `relevance_score` (0–1, higher is better).

**Why use this directly?** Use `/retrieve` when you want to verify what evidence exists before generating a draft. When you call `/drafts/generate`, retrieval happens automatically inside — you don't need to call `/retrieve` manually.

---

### Step 3 — Generate a draft

```bash
curl -X POST http://localhost:8000/drafts/generate \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Summarise the outstanding liens and title issues for the Fifth Avenue property",
    "draft_type": "title_review_summary"
  }'
```

The response includes:
- `draft_text` — the generated document
- `draft_id` — save this, you need it in Step 4
- `evidence_chunks` — the exact passages from your PDFs that the draft was based on
- `style_rules_applied` — any learned preferences already applied (empty on first use)

**Available draft types:**

| Type | Output structure |
|---|---|
| `title_review_summary` | Property ID, vesting, encumbrances, easements, recommendation |
| `case_fact_summary` | Parties, facts, key documents, disputed issues, current status |
| `notice_summary` | Notice type, basis, demands, deadlines, consequences |
| `document_checklist` | Numbered inventory of all documents found in the evidence |
| `internal_memo` | TO/FROM/RE memo with findings and recommendations |
| `general` | Free-form structured summary — use when unsure |

---

### Step 4 — Read the draft and edit it

Open the `draft_text` from the response. Read it, correct it, reorder sections, change tone — whatever you'd normally do when reviewing a first-pass document.

---

### Step 5 — Submit your edits so the system learns

```bash
curl -X POST http://localhost:8000/improvement/edit \
  -H "Content-Type: application/json" \
  -d '{
    "draft_id": "<draft_id from Step 3>",
    "draft_type": "title_review_summary",
    "original_text": "<paste the original draft_text>",
    "edited_text": "<paste your corrected version>",
    "operator_note": "Moved recommendation to top, added bold status labels"
  }'
```

The system will diff your two versions, ask Groq what style rules the changes reveal, and store them. For example it might learn:
- *"Always place the Recommendation section first"*
- *"Use bold STATUS labels on each encumbrance"*
- *"Number encumbrances (1)(2)(3), never bullet points"*

The next time you generate a draft of the same type, these rules are automatically applied.

---

### Checking what the system has learned

```bash
# See all learned style rules
curl http://localhost:8000/improvement/rules

# See improvement statistics
curl http://localhost:8000/improvement/stats

# Deactivate a bad rule
curl -X DELETE http://localhost:8000/improvement/rules/<rule_id>
```

---

## All endpoints

### Documents
| Method | Path | What it does |
|---|---|---|
| `POST` | `/documents/upload` | Upload and index a PDF |
| `POST` | `/documents/process-directory` | Bulk-index all PDFs in a folder |
| `GET` | `/documents` | List all indexed documents |
| `DELETE` | `/documents/{id}` | Remove a document from the index |

### Retrieval
| Method | Path | What it does |
|---|---|---|
| `POST` | `/retrieve` | Search for relevant passages (raw search, no draft written) |

### Drafts
| Method | Path | What it does |
|---|---|---|
| `POST` | `/drafts/generate` | Generate a grounded legal draft |
| `GET` | `/drafts/{draft_id}` | Fetch a previously generated draft |
| `GET` | `/drafts` | List all drafts from this session |
| `GET` | `/draft-types` | List available draft types with descriptions |

### Improvement
| Method | Path | What it does |
|---|---|---|
| `POST` | `/improvement/edit` | Submit your edited draft — system learns your style |
| `GET` | `/improvement/rules` | List all learned style rules |
| `GET` | `/improvement/edits` | Edit history |
| `DELETE` | `/improvement/rules/{id}` | Deactivate a bad rule |
| `GET` | `/improvement/stats` | Improvement loop statistics |

### System
| Method | Path | What it does |
|---|---|---|
| `GET` | `/health` | System status and index stats |

---

## How retrieval works

When you generate a draft or call `/retrieve`, the system uses a three-stage pipeline:

1. **Semantic search (FAISS + sentence-transformers)** — embeds your query using `all-MiniLM-L6-v2` and finds chunks that *mean* the same thing, even if the exact words differ
2. **Keyword scoring (BM25)** — boosts chunks that contain the exact legal terms from your query
3. **Diversity filter (MMR)** — prevents returning 5 near-identical chunks from the same paragraph; selects results that cover different aspects of the evidence

Final score = `70% semantic + 30% keyword`. These weights are tuned by default — no configuration needed.

---

## How document processing works

Every uploaded PDF goes through:

1. **Text extraction** — PyMuPDF reads digital text directly (fast, accurate)
2. **OCR fallback** — if a page has fewer than 50 characters, Tesseract runs on a 2× zoom render of that page
3. **Cleaning** — fixes Unicode ligatures, repairs hyphenated line breaks, removes page numbers and repeated headers/footers
4. **Sentence-level chunking** — splits text into chunks of ~300 characters at sentence boundaries (not arbitrary character positions), with 2-sentence overlap between chunks so context isn't lost at boundaries
5. **Metadata extraction** — automatically finds dates, monetary amounts, reference numbers, parties, and document type using regex patterns that work on any legal document

---

## How the improvement loop works

```
You generate a draft
        ↓
You read it and make corrections
        ↓
POST /improvement/edit  (original + your edited version)
        ↓
System diffs the two versions
        ↓
Groq analyses the diff: "what style rules does this reveal?"
        ↓
Rules stored in data/rules.json
        ↓
Next draft of this type → rules injected into system prompt automatically
```

Rules persist across server restarts. The more edits you submit, the more the drafts match your preferences.

---

## Running tests

```bash
# Run all 80 tests
python -m pytest tests/ -v

# Run a specific module
python -m pytest tests/test_document_processor.py -v
python -m pytest tests/test_retrieval_engine.py -v
python -m pytest tests/test_improvement_loop.py -v
python -m pytest tests/test_api.py -v
```

No API key is needed to run tests — Groq calls are mocked.

---
## Sample Inputs and Outputs

The `data/samples/` folder contains real request/response pairs for every stage
of the workflow, showing the system working end-to-end on the sample legal dataset.

| File | Endpoint | What it shows |
|---|---|---|
| `sample_processed_output.json` | `POST /documents/upload` | Extracted text, metadata, and chunks from `title_review_summary.pdf` |
| `sample_retrieval_output.json` | `POST /retrieve` | Ranked evidence passages retrieved for a query about property liens |
| `sample_draft_output.json` | `POST /drafts/generate` | A complete grounded title review summary with evidence attribution |
| `sample_improvement_output.json` | `POST /improvement/edit` | An operator edit submission and the style rules the system extracted from it |

These files follow the structure `request → response` so you can see exactly
what was sent and what the system returned. The `sample_draft_output.json` is
the most important — it shows a real generated draft alongside the exact evidence
chunks it was grounded in, demonstrating that no facts were invented.

---
## Sample documents

Running `python scripts/generate_samples.py` creates 6 synthetic legal PDFs in `data/raw/`. They simulate real-world messy inputs:

| File | Noise level | Content |
|---|---|---|
| `title_review_summary.pdf` | Clean | Property at 1420 Fifth Ave — Mechanics Lien, Deed of Trust |
| `case_fact_summary.pdf` | Moderate (4%) | Hartwell v. Nexus — $38.5M acquisition dispute |
| `legal_notice.pdf` | Clean | Tenant default notice — unpaid rent + lapsed insurance |
| `internal_memo_scanned.pdf` | Heavy (7%) | Privilege review — clawback recommendation |
| `contract_excerpt.pdf` | Page 2 noisy (6%) | Share Purchase Agreement — force majeure and default clauses |
| `handwritten_notes.pdf` | Very heavy (9%) | Trial prep notes — Hartwell v. Nexus |

The noise simulates real OCR errors (`l↔1↔I`, `O↔0`, `n→ri`, etc.) that Tesseract produces on real scanned documents.

---

## Further reading

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — system design, module breakdown, data flow
- [`docs/EVALUATION.md`](docs/EVALUATION.md) — retrieval accuracy, grounding evaluation, test coverage
