"""
Improvement Loop Module
=======================
Captures operator edits, learns reusable style rules, and injects them
into future draft generation prompts.

Cycle
-----
  1. CAPTURE  — store original + edited draft pair
  2. ANALYSE  — compute diff (what changed and how much)
  3. LEARN    — Groq LLM extracts reusable style rules from the diff
  4. STORE    — deduplicate and persist rules
  5. APPLY    — rules are injected into every subsequent generation prompt

Persistence  (data/)
  edits.json  — list of all captured edit records
  rules.json  — list of all active/inactive style rules

Why JSON instead of SQLite?
  The data set is small (dozens to hundreds of records) and write frequency
  is low (only on operator submissions). JSON is human-inspectable,
  zero-dependency, and trivially portable. No query complexity needed here.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

from groq import Groq, APIError

from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ── JSON store helpers ────────────────────────────────────────────────────────

class _JSONStore:
    """
    Simple list-of-dicts JSON store with atomic save.
    Thread-safety is not required (single-process FastAPI with low write rate).
    """

    def __init__(self, path: Path):
        self._path = path
        self._data: list[dict] = []
        self._load()

    def _load(self):
        if self._path.exists():
            self._data = json.loads(self._path.read_text(encoding="utf-8"))

    def _save(self):
        self._path.write_text(
            json.dumps(self._data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def append(self, record: dict):
        self._data.append(record)
        self._save()

    def update_where(self, key: str, value, patch: dict) -> bool:
        """Update first matching record in-place. Returns True if found."""
        for record in self._data:
            if record.get(key) == value:
                record.update(patch)
                self._save()
                return True
        return False

    def find(self, key: str, value) -> Optional[dict]:
        return next((r for r in self._data if r.get(key) == value), None)

    def filter(self, **kwargs) -> list[dict]:
        results = self._data
        for k, v in kwargs.items():
            results = [r for r in results if r.get(k) == v]
        return results

    def all(self) -> list[dict]:
        return list(self._data)

    def __len__(self) -> int:
        return len(self._data)


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class EditRecord:
    edit_id:       str
    draft_id:      str
    draft_type:    str
    original_text: str
    edited_text:   str
    diff_summary:  str
    operator_note: str
    created_at:    float


@dataclass
class StyleRule:
    rule_id:        str
    draft_type:     str          # specific type or "global"
    rule_text:      str
    source_edit_ids: list[str]
    confidence:     float
    active:         bool
    created_at:     float
    updated_at:     float


# ── Diff utilities ────────────────────────────────────────────────────────────

def _compute_diff_summary(original: str, edited: str) -> str:
    """Compact human-readable summary of what changed."""
    orig_lines = original.splitlines(keepends=True)
    edit_lines = edited.splitlines(keepends=True)
    diff = list(difflib.unified_diff(
        orig_lines, edit_lines,
        fromfile="original", tofile="edited", lineterm="",
    ))
    added   = [l[1:].strip() for l in diff if l.startswith("+") and not l.startswith("+++")]
    removed = [l[1:].strip() for l in diff if l.startswith("-") and not l.startswith("---")]

    parts = []
    if removed:
        parts.append("REMOVED:\n" + "\n".join(f"  - {r}" for r in removed[:10]))
    if added:
        parts.append("ADDED:\n"   + "\n".join(f"  + {a}" for a in added[:10]))

    change_ratio = 1 - difflib.SequenceMatcher(None, original, edited).ratio()
    parts.append(f"Change ratio: {change_ratio:.1%}")
    return "\n".join(parts) if parts else "No significant differences."


def _is_substantial(original: str, edited: str) -> bool:
    """True when the edit is large enough to learn from (>3% change)."""
    return difflib.SequenceMatcher(None, original, edited).ratio() < 0.97


def _is_duplicate(new_rule: str, existing_rules: list[str]) -> bool:
    """True when a semantically similar rule already exists (>80% match)."""
    norm_new = re.sub(r"\s+", " ", new_rule.lower()).strip()
    for existing in existing_rules:
        norm_ex = re.sub(r"\s+", " ", existing.lower()).strip()
        if difflib.SequenceMatcher(None, norm_new, norm_ex).ratio() > 0.80:
            return True
    return False


# ── Core improvement loop ─────────────────────────────────────────────────────

class ImprovementLoop:
    """
    Captures operator edits, extracts style rules via Groq, and serves
    those rules back to the DraftGenerator at generation time.

    Usage:
        loop = ImprovementLoop()
        loop.capture_edit(draft_id, draft_type, original, edited)
        rules = loop.get_active_rules(draft_type)
    """

    def __init__(self, data_dir: Optional[str] = None):
        dir_path = Path(data_dir or settings.DATA_DIR)
        dir_path.mkdir(parents=True, exist_ok=True)

        self._edits = _JSONStore(dir_path / "edits.json")
        self._rules = _JSONStore(dir_path / "rules.json")
        self._client = Groq(api_key=settings.GROQ_API_KEY)

    # ── 1. CAPTURE ────────────────────────────────────────────────────────────

    def capture_edit(
        self,
        draft_id: str,
        draft_type: str,
        original_text: str,
        edited_text: str,
        operator_note: str = "",
    ) -> EditRecord:
        """
        Record an operator edit and trigger rule extraction.

        Returns an EditRecord with diff_summary populated.
        If the edit is trivial (<3% change) rule extraction is skipped.
        """
        diff_summary = _compute_diff_summary(original_text, edited_text)
        edit_id = hashlib.md5(
            f"{draft_id}{edited_text[:80]}".encode()
        ).hexdigest()[:16]

        record = EditRecord(
            edit_id=edit_id,
            draft_id=draft_id,
            draft_type=draft_type,
            original_text=original_text,
            edited_text=edited_text,
            diff_summary=diff_summary,
            operator_note=operator_note,
            created_at=time.time(),
        )

        # Avoid storing duplicate edits
        if not self._edits.find("edit_id", edit_id):
            self._edits.append(asdict(record))

        if _is_substantial(original_text, edited_text):
            self._extract_and_store_rules(
                edit_id, draft_type, original_text,
                edited_text, diff_summary, operator_note,
            )
        else:
            logger.info(f"Edit {edit_id} is trivial — skipping rule extraction.")

        logger.info(f"Captured edit {edit_id} for draft_type='{draft_type}'")
        return record

    # ── 2+3. ANALYSE + LEARN ─────────────────────────────────────────────────

    def _extract_and_store_rules(
        self,
        edit_id: str,
        draft_type: str,
        original: str,
        edited: str,
        diff_summary: str,
        operator_note: str,
    ) -> list[StyleRule]:
        logger.info(f"Extracting style rules from edit {edit_id} via Groq...")

        raw_rules = self._call_groq_for_rules(
            draft_type, original, edited, diff_summary, operator_note
        )
        if not raw_rules:
            logger.info("No rules extracted.")
            return []

        existing_texts = self.get_active_rules(draft_type) + self.get_active_rules("global")
        stored: list[StyleRule] = []

        for rule_text in raw_rules:
            rule_text = rule_text.strip()
            if len(rule_text) < 10:
                continue
            if _is_duplicate(rule_text, existing_texts):
                logger.debug(f"Skipping duplicate rule: {rule_text[:60]}")
                continue

            rule = self._store_rule(rule_text, draft_type, edit_id)
            existing_texts.append(rule_text)   # prevent intra-batch duplicates
            stored.append(rule)

        logger.info(f"Stored {len(stored)} new style rule(s) from edit {edit_id}")
        return stored

    def _call_groq_for_rules(
        self,
        draft_type: str,
        original: str,
        edited: str,
        diff_summary: str,
        operator_note: str,
    ) -> list[str]:
        """Ask Groq to extract reusable style rules from the operator diff."""
        prompt = f"""You are analysing an operator's edit to a legal draft to extract reusable writing rules.

DRAFT TYPE: {draft_type.upper().replace("_", " ")}

DIFF SUMMARY (what changed):
{diff_summary}

ORIGINAL DRAFT (first 600 chars):
{original[:600]}

EDITED VERSION (first 600 chars):
{edited[:600]}

OPERATOR NOTE: {operator_note or "(none)"}

Identify 1–5 concise, reusable style or content rules this edit reveals.
Rules should apply to future drafts of the same type.

Consider: tone, structure, section ordering, formatting, level of detail,
how missing information is handled, legal phrasing preferences.

Output ONLY a JSON array of rule strings. No preamble, no markdown fences.
Example: ["Always include a Recommendation section.", "Number encumbrances (1)(2)(3)."]
If no meaningful rules can be extracted, return: []"""

        try:
            response = self._client.chat.completions.create(
                model=settings.GROQ_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=400,
                temperature=0.2,
            )
            raw = response.choices[0].message.content.strip()
            raw = re.sub(r"^```json|^```|```$", "", raw, flags=re.MULTILINE).strip()
            rules = json.loads(raw)
            if isinstance(rules, list):
                return [str(r) for r in rules if r]
        except (json.JSONDecodeError, APIError, IndexError, Exception) as exc:
            logger.warning(f"Rule extraction failed: {exc}")
        return []

    # ── 4. STORE ──────────────────────────────────────────────────────────────

    def _store_rule(self, rule_text: str, draft_type: str, edit_id: str) -> StyleRule:
        rule_id = hashlib.md5(f"{draft_type}{rule_text}".encode()).hexdigest()[:16]
        now = time.time()
        rule = StyleRule(
            rule_id=rule_id,
            draft_type=draft_type,
            rule_text=rule_text,
            source_edit_ids=[edit_id],
            confidence=1.0,
            active=True,
            created_at=now,
            updated_at=now,
        )
        if not self._rules.find("rule_id", rule_id):
            self._rules.append(asdict(rule))
        return rule

    # ── 5. APPLY ──────────────────────────────────────────────────────────────

    def get_active_rules(self, draft_type: str) -> list[str]:
        """
        Return active rule texts for a given draft_type.
        Also includes rules stored as 'global' (apply to all types).
        """
        rules = [
            r["rule_text"] for r in self._rules.all()
            if r.get("active") and r.get("draft_type") in (draft_type, "global")
        ]
        return rules

    def record_rule_usage(self, rule_texts: list[str], draft_id: str):
        """No-op placeholder — usage tracking kept for API compatibility."""
        pass

    # ── Inspection / management ───────────────────────────────────────────────

    def list_edits(self, draft_type: Optional[str] = None) -> list[dict]:
        edits = self._edits.all()
        if draft_type:
            edits = [e for e in edits if e.get("draft_type") == draft_type]
        # Return without full text to keep response lean
        return [
            {k: v for k, v in e.items() if k not in ("original_text", "edited_text")}
            for e in sorted(edits, key=lambda x: x.get("created_at", 0), reverse=True)
        ]

    def list_rules(
        self,
        draft_type: Optional[str] = None,
        active_only: bool = True,
    ) -> list[dict]:
        rules = self._rules.all()
        if draft_type:
            rules = [r for r in rules if r.get("draft_type") in (draft_type, "global")]
        if active_only:
            rules = [r for r in rules if r.get("active")]
        return sorted(rules, key=lambda x: (-x.get("confidence", 0), -x.get("created_at", 0)))

    def deactivate_rule(self, rule_id: str) -> bool:
        updated = self._rules.update_where(
            "rule_id", rule_id,
            {"active": False, "updated_at": time.time()},
        )
        if updated:
            logger.info(f"Deactivated rule {rule_id}")
        return updated

    def get_improvement_stats(self) -> dict:
        all_edits = self._edits.all()
        active_rules = [r for r in self._rules.all() if r.get("active")]
        by_type: dict[str, int] = {}
        for e in all_edits:
            dt = e.get("draft_type", "unknown")
            by_type[dt] = by_type.get(dt, 0) + 1
        return {
            "total_edits_captured": len(all_edits),
            "active_style_rules":   len(active_rules),
            "total_rule_usages":    0,   # reserved for future click-feedback
            "edits_by_draft_type":  by_type,
        }
