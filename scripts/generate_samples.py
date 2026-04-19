"""
Generate synthetic legal sample documents that mimic real-world messy inputs.

Documents produced
------------------
1. title_review_summary.pdf    — clean typed document (direct extraction)
2. case_fact_summary.pdf       — moderate OCR noise (simulated scan)
3. legal_notice.pdf            — clean formal notice
4. internal_memo_scanned.pdf   — heavy OCR noise (bad scan simulation)
5. contract_excerpt.pdf        — multi-page, page 2 heavily noisy
6. handwritten_notes.pdf       — very noisy (simulated handwritten scan)

Noise model
-----------
Characters are randomly swapped for visually similar alternatives at a
configurable rate. This simulates real Tesseract OCR errors:
  l  →  1 | I        O  →  0        A  →  /\
  n  →  ri           m  →  rn       h  →  li
  fi →  f1           fi →  fj       etc.
Spaces and newlines are never corrupted so line structure stays intact.
"""

import random
import fitz  # PyMuPDF
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Noise model ───────────────────────────────────────────────────────────────

# Maps each char to plausible OCR confusables
_CONFUSABLES: dict[str, list[str]] = {
    "l": ["1", "I", "|"],
    "I": ["l", "1", "|"],
    "O": ["0", "o"],
    "o": ["0", "O"],
    "0": ["O", "o"],
    "1": ["l", "I"],
    "n": ["ri", "m"],
    "m": ["rn", "nn"],
    "h": ["li", "h"],
    "a": [",", "o"],
    "e": ["c", "o"],
    "f": ["f", "f"],
    "i": ["l", "1"],
    "t": ["+", "l"],
    "g": ["q", "9"],
    "s": ["5", "S"],
    "S": ["5", "s"],
    "B": ["8", "R"],
    ".": [",", ";"],
    ",": [".", ";"],
}


def _corrupt(text: str, rate: float) -> str:
    """Apply character-level OCR noise at the given rate."""
    if rate <= 0:
        return text
    out: list[str] = []
    for ch in text:
        if ch in (" ", "\n", "\t"):
            out.append(ch)
        elif ch in _CONFUSABLES and random.random() < rate:
            out.append(random.choice(_CONFUSABLES[ch]))
        else:
            out.append(ch)
    return "".join(out)


# ── PDF helpers ───────────────────────────────────────────────────────────────

PAGE_W, PAGE_H = 612, 792
MARGIN_X, MARGIN_Y = 55, 60
LINE_H = 15          # pixels per line at font_size 11
FONT = "helv"


def _write_page(doc: fitz.Document, lines: list[str],
                font_size: int = 11, noise_rate: float = 0.0) -> None:
    """
    Write lines onto one or more pages of `doc`.
    Lines that would overflow a page are automatically carried to a new page.
    Noise is applied per-character at `noise_rate`.
    """
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    y = MARGIN_Y
    max_y = PAGE_H - MARGIN_Y
    lh = font_size + 4

    for raw_line in lines:
        text = _corrupt(raw_line, noise_rate) if raw_line.strip() else raw_line
        # New page if we'd overflow
        if y + lh > max_y:
            page = doc.new_page(width=PAGE_W, height=PAGE_H)
            y = MARGIN_Y
        page.insert_text(
            (MARGIN_X, y), text,
            fontname=FONT, fontsize=font_size, color=(0, 0, 0)
        )
        y += lh


def _save(doc: fitz.Document, name: str) -> None:
    path = OUTPUT_DIR / name
    doc.save(str(path))
    doc.close()
    print(f"  ✓  {name}  ({(OUTPUT_DIR / name).stat().st_size // 1024} KB)")


# ── Document 1: Title Review Summary — CLEAN ─────────────────────────────────

def create_title_review() -> None:
    doc = fitz.open()
    lines = [
        "PEARSON SPECTER LITT LLP",
        "TITLE REVIEW SUMMARY",
        "=" * 58,
        "",
        "File Reference :  PSL-2024-TR-0892",
        "Prepared By    :  Harvey Specter, Senior Partner",
        "Review Date    :  March 14, 2024",
        "Property Addr  :  1420 Fifth Avenue, New York, NY 10028",
        "Client         :  Coastal Development Partners LLC",
        "",
        "I. PROPERTY IDENTIFICATION",
        "",
        "Legal Description: Lot 14, Block 22, Manhattan Grid",
        "  Section 7, Map Book 44, Page 112, County Clerk NY.",
        "Tax Parcel ID:     10028-022-0014",
        "Deed Book/Page:    DB 4812 / PG 334",
        "",
        "II. VESTING",
        "",
        "Title vested in Meridian Holdings Inc., a Delaware",
        "corporation, per Warranty Deed recorded June 3, 2019,",
        "Instrument No. 2019-0044821.",
        "",
        "III. ENCUMBRANCES AND LIENS",
        "",
        "1. Deed of Trust — First National Bank of New York",
        "   Principal: $4,200,000 | Dated: May 28, 2019",
        "   Recorded: June 3, 2019 | Instr. No. 2019-0044822",
        "   STATUS: OUTSTANDING — payoff required at closing.",
        "",
        "2. Mechanics Lien — Allied Construction Group",
        "   Amount: $87,500 | Filed: January 9, 2024",
        "   Instrument No.: 2024-0003301",
        "   STATUS: UNRESOLVED — requires immediate attention.",
        "",
        "3. Municipal Assessment — Sidewalk Repair",
        "   Amount: $3,200 | Levied: February 1, 2024",
        "   STATUS: UNPAID.",
        "",
        "IV. EASEMENTS",
        "",
        "Utility easement in favor of ConEd — 10-foot strip",
        "along northern boundary, recorded 1987, Book 1102/88.",
        "",
        "V. TITLE EXCEPTIONS AND OBSERVATIONS",
        "",
        "- Mechanics Lien must be released or bonded before close.",
        "- 2017 survey on file; updated ALTA survey recommended.",
        "- Zoning R-8 residential; verify commercial use compliance.",
        "",
        "VI. RECOMMENDATION",
        "",
        "Title is NOT clear for transfer in current condition.",
        "Resolution of items III.2 and III.3 is required.",
        "Updated survey strongly advised prior to closing.",
        "",
        "Prepared by:  Harvey Specter",
        "Reviewed by:  Louis Litt",
        "Date:         March 14, 2024",
    ]
    _write_page(doc, lines, noise_rate=0.0)
    _save(doc, "title_review_summary.pdf")


# ── Document 2: Case Fact Summary — MODERATE NOISE ───────────────────────────

def create_case_fact_summary() -> None:
    doc = fitz.open()
    lines = [
        "INTERNAL CASE FACT SUMMARY",
        "CONFIDENTIAL — ATTORNEY WORK PRODUCT",
        "=" * 58,
        "",
        "Matter No. :  PSL-2023-LIT-1147",
        "Case Style :  Hartwell Industries v. Nexus Capital Group",
        "Court      :  U.S. District Court, S.D.N.Y.",
        "Judge      :  Hon. Patricia Okafor",
        "Counsel    :  Mike Ross (lead), Rachel Zane (assoc.)",
        "Date       :  November 5, 2023",
        "",
        "BACKGROUND",
        "",
        "Plaintiff Hartwell Industries Inc. entered into a Share",
        "Purchase Agreement (SPA) with Defendant Nexus Capital",
        "Group dated February 12, 2022 for acquisition of Hartwell",
        "Precision Parts LLC for total consideration of $38,500,000.",
        "",
        "Nexus made an initial deposit of $3,850,000 (10 pct) on",
        "February 28, 2022 per Section 4.2 of the SPA.",
        "",
        "ALLEGED BREACH",
        "",
        "Nexus failed to complete the acquisition by the agreed",
        "closing date of August 15, 2022. Nexus claims force majeure",
        "due to global supply chain disruptions affecting financing.",
        "Hartwell disputes this characterisation.",
        "",
        "KEY DOCUMENTS IN FILE",
        "",
        "  [1] Share Purchase Agreement, Feb 12 2022",
        "  [2] Deposit Receipt, Feb 28 2022, $3,850,000",
        "  [3] Extension Amendment No. 1, May 3 2022",
        "  [4] Nexus Notice of Inability to Close, Aug 14 2022",
        "  [5] Hartwell Demand Letter, Aug 22 2022",
        "  [6] Expert Valuation Report, Lighthouse Partners, Oct 2023",
        "",
        "DISPUTED FACTS",
        "",
        "- Whether force majeure clause (SPA Sec.11.4) applies.",
        "- Whether Nexus financing failure is material breach or",
        "  excused non-performance.",
        "- Quantum of damages: Hartwell claims $8.2M lost profits",
        "  plus return of deposit. Nexus disputes lost profit calc.",
        "",
        "CURRENT STATUS",
        "",
        "Discovery closed October 31 2023. Expert depositions",
        "scheduled December 2023. Trial date: March 10, 2024.",
        "",
        "Prepared by: Mike Ross, Associate",
        "Supervising: Harvey Specter, Senior Partner",
    ]
    _write_page(doc, lines, noise_rate=0.04)
    _save(doc, "case_fact_summary.pdf")


# ── Document 3: Legal Notice — CLEAN ─────────────────────────────────────────

def create_legal_notice() -> None:
    doc = fitz.open()
    lines = [
        "NOTICE OF DEFAULT AND DEMAND FOR CURE",
        "=" * 58,
        "",
        "Date      :  April 2, 2024",
        "Reference :  PSL/ND/2024/0044",
        "",
        "TO:",
        "  Orion Real Estate Fund II LP",
        "  c/o Orion Asset Management",
        "  888 Park Avenue, Suite 1200, New York, NY 10065",
        "",
        "FROM:",
        "  Pearson Specter Litt LLP",
        "  on behalf of Grand Central Properties Inc.",
        "  100 Avenue of the Americas, New York, NY 10013",
        "",
        "RE: Default under Commercial Lease Agreement dated",
        "    September 1, 2021 (the 'Lease') for premises at",
        "    350 Lexington Avenue, Floors 18-20, NY 10016",
        "",
        "NOTICE OF DEFAULT",
        "",
        "Tenant is in DEFAULT under the Lease as follows:",
        "",
        "  1. NON-PAYMENT OF RENT",
        "     Monthly base rent of $142,500 for March 2024",
        "     remains unpaid. Due date: March 1, 2024",
        "     per Lease Section 5.1.",
        "",
        "  2. FAILURE TO MAINTAIN INSURANCE",
        "     Tenant failed to provide evidence of commercial",
        "     general liability insurance per Lease Section 14.3.",
        "     Coverage lapsed February 28, 2024.",
        "",
        "DEMAND FOR CURE",
        "",
        "Per Lease Section 19.2, Tenant has FIFTEEN (15) calendar",
        "days from this notice date to:",
        "",
        "  (a) Pay all outstanding rent, late fees ($7,125),",
        "      and interest accrued at 1.5% per month; and",
        "  (b) Provide valid certificate of insurance per",
        "      Lease Exhibit C specifications.",
        "",
        "FAILURE TO CURE",
        "",
        "Failure to cure will result in Landlord exercising all",
        "rights under the Lease and New York law, including",
        "termination of the Lease and commencement of eviction.",
        "",
        "This notice is given without prejudice to other remedies.",
        "",
        "Sincerely,",
        "Donna Paulsen, Legal Administrator",
        "Pearson Specter Litt LLP | Tel: (212) 555-0100",
    ]
    _write_page(doc, lines, noise_rate=0.0)
    _save(doc, "legal_notice.pdf")


# ── Document 4: Internal Memo — HEAVY NOISE ──────────────────────────────────

def create_internal_memo() -> None:
    doc = fitz.open()
    lines = [
        "MEMORANDUM",
        "=" * 58,
        "",
        "TO   :  Harvey Specter",
        "FROM :  Rachel Zane, Associate",
        "DATE :  December 18, 2023",
        "RE   :  Privilege Review — Cassidy v. Wellstone Pharma",
        "REF  :  PSL-2023-LIT-0988",
        "CLASS:  ATTORNEY-CLIENT PRIVILEGED",
        "",
        "PURPOSE",
        "",
        "This memo summarises the privilege review of approximately",
        "4,200 documents produced by Wellstone Pharma in response",
        "to Plaintiff's Second Request for Production.",
        "",
        "FINDINGS",
        "",
        "Total documents reviewed      :  4,214",
        "Clearly privileged (withheld) :    312",
        "Partially privileged (redacted):    88",
        "Producible without redaction  :  3,814",
        "",
        "Notable privileged documents include:",
        "",
        "  - 47 emails between Wellstone in-house counsel",
        "    James Kroft Esq. and executive team re: clinical",
        "    trial risk assessment, dated Aug-Oct 2021.",
        "  - 12 draft regulatory submissions with counsel",
        "    annotations marked DO NOT PRODUCE PRIVILEGED.",
        "  - 8 litigation hold notices issued by Kroft, Aug 2022.",
        "",
        "CONCERNS",
        "",
        "Three documents appear inadvertently produced in prior",
        "batch (Bates Nos. WP-004412, WP-004413, WP-004418).",
        "These contain explicit legal strategy discussion.",
        "Recommend immediate clawback notice under FRE 502(b).",
        "",
        "Two emails (WP-009201, WP-009202) involve third-party",
        "consultant Dr. Anita Shah. Privilege status unclear.",
        "Recommend targeted in camera review by the Court.",
        "",
        "RECOMMENDATIONS",
        "",
        "1. Issue clawback letter to opposing counsel within 48 hrs.",
        "2. File motion to claw back WP-004412, 004413, 004418.",
        "3. Prepare privilege log for all 400 withheld/redacted docs.",
        "4. Schedule partner review of Dr. Shah email chain.",
        "",
        "Rachel Zane | Associate, Litigation Group",
        "Pearson Specter Litt LLP",
    ]
    _write_page(doc, lines, noise_rate=0.07)
    _save(doc, "internal_memo_scanned.pdf")


# ── Document 5: Contract Excerpt — CLEAN p1 / NOISY p2 ───────────────────────

def create_contract_excerpt() -> None:
    doc = fitz.open()

    page1 = [
        "SHARE PURCHASE AGREEMENT (Excerpt)",
        "=" * 58,
        "",
        "This Share Purchase Agreement ('Agreement') is entered",
        "into as of February 12, 2022, by and between:",
        "",
        "  HARTWELL INDUSTRIES INC., a Delaware corporation",
        "  ('Seller'); and",
        "",
        "  NEXUS CAPITAL GROUP LLC, a New York LLC ('Buyer').",
        "",
        "RECITALS",
        "",
        "WHEREAS Seller owns 100% of the issued and outstanding",
        "shares of Hartwell Precision Parts LLC, a Delaware LLC",
        "(the 'Company');",
        "",
        "WHEREAS Seller desires to sell, and Buyer desires to",
        "purchase, all such shares on the terms set forth herein;",
        "",
        "NOW THEREFORE the parties agree as follows:",
        "",
        "ARTICLE 1 — DEFINITIONS",
        "",
        "1.1 'Closing' means consummation of the purchase and sale",
        "    of the Shares contemplated by this Agreement.",
        "",
        "1.2 'Closing Date' means August 15, 2022, or such other",
        "    date as the parties may agree in writing.",
        "",
        "1.3 'Purchase Price' means $38,500,000.",
        "",
        "ARTICLE 4 — PURCHASE PRICE AND PAYMENT",
        "",
        "4.1 Purchase Price. Aggregate consideration: $38,500,000.",
        "",
        "4.2 Deposit. Within five (5) business days of execution,",
        "    Buyer shall deposit $3,850,000 into escrow.",
        "",
        "4.3 Balance. The balance of $34,650,000 shall be paid",
        "    at Closing by wire transfer of immediately available funds.",
    ]

    page2 = [
        "ARTICLE 11 — FORCE MAJEURE",
        "",
        "11.4 Neither party shall be liable for failure or delay",
        "     caused by circumstances beyond reasonable control,",
        "     including acts of God, war, pandemic, government",
        "     action, or disruption of financial markets.",
        "     (each a 'Force Majeure Event').",
        "",
        "     The claiming party shall give written notice within",
        "     five (5) business days of the Force Majeure Event.",
        "",
        "     If Force Majeure continues more than sixty (60) days,",
        "     either party may terminate without liability.",
        "",
        "ARTICLE 19 — DEFAULT AND REMEDIES",
        "",
        "19.1 Buyer Default. If Buyer fails to close for reasons",
        "     other than a Force Majeure Event, Seller may:",
        "     (a) retain the Deposit as liquidated damages; or",
        "     (b) seek specific performance and actual damages.",
        "",
        "19.2 Seller's Notice. Prior to exercising remedies,",
        "     Seller shall provide written notice of default and",
        "     a ten (10) day cure period.",
        "",
        "SIGNATURES",
        "",
        "HARTWELL INDUSTRIES INC.",
        "By: ___________________________",
        "    Richard Hartwell, CEO | Date: February 12, 2022",
        "",
        "NEXUS CAPITAL GROUP LLC",
        "By: ___________________________",
        "    Marcus Webb, Managing Partner | Date: Feb 12, 2022",
    ]

    _write_page(doc, page1, noise_rate=0.0)
    _write_page(doc, page2, noise_rate=0.06)
    _save(doc, "contract_excerpt.pdf")


# ── Document 6: Handwritten Notes — VERY NOISY ───────────────────────────────

def create_handwritten_notes() -> None:
    doc = fitz.open()
    lines = [
        "[ SCANNED HANDWRITTEN NOTES — Harvey Specter ]",
        "[ Date: approx. March 2024 — Trial Prep ]",
        "=" * 58,
        "",
        "Hartwell v Nexus — Key Arguments",
        "",
        "Force majeure does NOT apply because:",
        "  - Nexus financing failure = internal business risk",
        "  - Supply chain disruption foreseeable by Feb 2022",
        "  - Nexus never gave 5-day notice (SPA Sec. 11.4)",
        "  - Internal emails show they chose not to re-syndicate",
        "",
        "Damages (rough calc):",
        "  Lost profits : $8.2M per Lighthouse report",
        "  Deposit      : $3.85M",
        "  Total claim  : approx $12M+",
        "",
        "Witness strategy:",
        "  - Richard Hartwell (CEO) — direct examination",
        "  - Dr. Elaine Chow (valuation expert) — qualify first",
        "  - Marcus Webb (Nexus) — adverse, use Exhibit 14",
        "",
        "Watch: Webb will argue general market conditions.",
        "Counter: Nexus had 6 months to re-syndicate and",
        "chose not to. Exh 14 (internal Nexus emails) shows",
        "deliberate decision, not force majeure.",
        "",
        "Open items before March 10 trial:",
        "  [ ] Motion in limine re Webb prior bankruptcy",
        "  [ ] Confirm Dr. Chow availability March 10",
        "  [ ] Review Nexus late-filed exhibit list",
        "  [ ] Confirm settlement demand still on table?",
        "  [ ] File proposed jury instructions by Feb 28",
    ]
    _write_page(doc, lines, font_size=12, noise_rate=0.09)
    _save(doc, "handwritten_notes.pdf")


# ── Run all ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"\nGenerating sample legal documents → {OUTPUT_DIR}\n")
    create_title_review()
    create_case_fact_summary()
    create_legal_notice()
    create_internal_memo()
    create_contract_excerpt()
    create_handwritten_notes()
    print("\nDone.\n")
