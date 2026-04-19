"""
Tests — Improvement Loop (JSON stores, Groq mocked)
"""
import difflib
import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.improvement.loop import (
    ImprovementLoop,
    _JSONStore,
    _compute_diff_summary,
    _is_duplicate,
    _is_substantial,
)


# ── _JSONStore unit tests ─────────────────────────────────────────────────────

def test_json_store_empty_on_new_file(tmp_path):
    store = _JSONStore(tmp_path / "test.json")
    assert store.all() == []
    assert len(store) == 0


def test_json_store_append_and_persist(tmp_path):
    p = tmp_path / "data.json"
    store = _JSONStore(p)
    store.append({"id": "1", "value": "hello"})
    # Reload from disk
    store2 = _JSONStore(p)
    assert len(store2) == 1
    assert store2.all()[0]["value"] == "hello"


def test_json_store_find(tmp_path):
    store = _JSONStore(tmp_path / "find.json")
    store.append({"rule_id": "abc", "text": "Rule A"})
    store.append({"rule_id": "xyz", "text": "Rule B"})
    result = store.find("rule_id", "abc")
    assert result is not None
    assert result["text"] == "Rule A"
    assert store.find("rule_id", "missing") is None


def test_json_store_update_where(tmp_path):
    store = _JSONStore(tmp_path / "update.json")
    store.append({"rule_id": "r1", "active": True})
    updated = store.update_where("rule_id", "r1", {"active": False})
    assert updated is True
    assert store.find("rule_id", "r1")["active"] is False


def test_json_store_filter(tmp_path):
    store = _JSONStore(tmp_path / "filter.json")
    store.append({"draft_type": "general", "active": True})
    store.append({"draft_type": "internal_memo", "active": True})
    store.append({"draft_type": "general", "active": False})
    results = store.filter(draft_type="general")
    assert len(results) == 2


# ── Pure function tests ───────────────────────────────────────────────────────

def test_diff_summary_detects_additions():
    original = "Line one.\nLine two."
    edited   = "Line one.\nLine two.\nLine three added."
    summary  = _compute_diff_summary(original, edited)
    assert "ADDED" in summary
    assert "Line three added" in summary


def test_diff_summary_detects_removals():
    original = "Line one.\nLine two.\nLine three."
    edited   = "Line one.\nLine two."
    summary  = _compute_diff_summary(original, edited)
    assert "REMOVED" in summary


def test_is_substantial_true():
    a = "The quick brown fox jumped over the lazy dog."
    b = "A completely different sentence with no similarity at all."
    assert _is_substantial(a, b) is True


def test_is_substantial_false_identical():
    a = "The quick brown fox."
    assert _is_substantial(a, a) is False


def test_is_duplicate_true():
    existing = ["Always include a recommendation section at the end."]
    new_rule = "Always add a recommendation section at the conclusion."
    assert _is_duplicate(new_rule, existing) is True


def test_is_duplicate_false():
    existing = ["Use numbered lists for encumbrances."]
    new_rule  = "Always place the recommendation at the top of the document."
    assert _is_duplicate(new_rule, existing) is False


# ── ImprovementLoop integration tests (Groq mocked) ──────────────────────────

@pytest.fixture
def loop(tmp_path):
    """ImprovementLoop backed by a temp data dir, Groq mocked."""
    with patch("src.improvement.loop.Groq") as MockGroq:
        mock_client = MagicMock()
        MockGroq.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices[0].message.content = json.dumps([
            "Always include a recommendation section.",
            "Use numbered lists for encumbrances.",
        ])
        mock_client.chat.completions.create.return_value = mock_response
        inst = ImprovementLoop(data_dir=str(tmp_path))
        yield inst


def _big_change(prefix: str) -> tuple[str, str]:
    original = f"{prefix} original content here. " * 20
    edited   = f"{prefix} significantly revised and different version. " * 20
    return original, edited


def test_capture_edit_stores_record(loop, tmp_path):
    orig, edited = _big_change("Alpha")
    loop.capture_edit("draft_001", "general", orig, edited)
    edits = loop.list_edits()
    assert len(edits) >= 1
    assert edits[0]["draft_id"] == "draft_001"


def test_capture_edit_extracts_rules(loop, tmp_path):
    orig, edited = _big_change("Beta")
    loop.capture_edit("draft_002", "title_review_summary", orig, edited)
    rules = loop.list_rules(draft_type="title_review_summary")
    assert len(rules) >= 1
    assert rules[0]["rule_text"] in [
        "Always include a recommendation section.",
        "Use numbered lists for encumbrances.",
    ]


def test_get_active_rules_returns_list(loop):
    orig, edited = _big_change("Gamma")
    loop.capture_edit("draft_003", "internal_memo", orig, edited)
    rules = loop.get_active_rules("internal_memo")
    assert isinstance(rules, list)


def test_trivial_edit_skips_extraction(loop):
    text = "Identical text. " * 30
    loop.capture_edit("draft_004", "general", text, text)
    # No rules extracted for identical text
    rules = loop.list_rules()
    assert len(rules) == 0


def test_deactivate_rule(loop):
    orig, edited = _big_change("Delta")
    loop.capture_edit("draft_005", "notice_summary", orig, edited)
    rules = loop.list_rules(draft_type="notice_summary")
    if rules:
        rule_id = rules[0]["rule_id"]
        loop.deactivate_rule(rule_id)
        active = loop.list_rules(draft_type="notice_summary", active_only=True)
        assert not any(r["rule_id"] == rule_id for r in active)


def test_duplicate_rules_not_stored(loop):
    """Same edit submitted twice should not create duplicate rules."""
    orig, edited = _big_change("Epsilon")
    loop.capture_edit("draft_006", "general", orig, edited)
    loop.capture_edit("draft_007", "general", orig, edited + " extra")
    rules = loop.list_rules(draft_type="general")
    texts = [r["rule_text"] for r in rules]
    for i, r1 in enumerate(texts):
        for r2 in texts[i + 1:]:
            ratio = difflib.SequenceMatcher(None, r1.lower(), r2.lower()).ratio()
            assert ratio < 0.80, f"Duplicate rules:\n  {r1}\n  {r2}"


def test_improvement_stats(loop):
    orig, edited = _big_change("Zeta")
    loop.capture_edit("draft_008", "case_fact_summary", orig, edited)
    stats = loop.get_improvement_stats()
    assert stats["total_edits_captured"] >= 1
    assert "active_style_rules" in stats
    assert "edits_by_draft_type" in stats


def test_json_files_created(loop, tmp_path):
    """edits.json and rules.json should exist after first capture."""
    orig, edited = _big_change("Eta")
    loop.capture_edit("draft_009", "general", orig, edited)
    assert (tmp_path / "edits.json").exists()
    assert (tmp_path / "rules.json").exists()


def test_rules_persist_across_instances(tmp_path):
    """Rules written by one instance are readable by a new instance."""
    with patch("src.improvement.loop.Groq") as MockGroq:
        mock_client = MagicMock()
        MockGroq.return_value = mock_client
        mock_response = MagicMock()
        mock_response.choices[0].message.content = '["Persist this rule across restarts."]'
        mock_client.chat.completions.create.return_value = mock_response

        loop1 = ImprovementLoop(data_dir=str(tmp_path))
        orig, edited = _big_change("Theta")
        loop1.capture_edit("draft_010", "general", orig, edited)

        loop2 = ImprovementLoop(data_dir=str(tmp_path))
        rules = loop2.get_active_rules("general")
        assert any("Persist this rule" in r for r in rules)
