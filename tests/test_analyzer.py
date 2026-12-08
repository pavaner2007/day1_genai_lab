"""Unit tests for Mode 2: Schema-Validated JSON Document Analyzer."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from main import main
from src.analyzer import DocumentAnalyzer
from src.schemas import DocumentAnalysis, PriorityLevel


class FakeModels:
    """In-memory fake for client.models."""

    def __init__(self, response: SimpleNamespace) -> None:
        self._response = response
        self.calls: list[dict] = []

    def generate_content(self, *, model: str, contents: str, config=None):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self._response


class FakeAnalyzerClient:
    """In-memory fake GenAI client for DocumentAnalyzer tests."""

    def __init__(self, response: SimpleNamespace) -> None:
        self.models = FakeModels(response)


def test_analyzer_validates_json_payload_and_normalizes_tags(caplog) -> None:
    caplog.set_level(logging.INFO)
    payload = {
        "summary": "  Checkout latency spiked due to an unindexed query.  ",
        "tags": ["Payments", "postgres", "PAYMENTS", "  incident  "],
        "priority": "critical",
        "action_items": [
            {
                "task": "  Add composite index on payment_intents  ",
                "owner": "Alex Kim",
                "due_date": "2026-12-10",
            }
        ],
    }
    response = SimpleNamespace(
        parsed=None,
        text=json.dumps(payload),
        usage_metadata=SimpleNamespace(
            prompt_token_count=120,
            candidates_token_count=45,
            thoughts_token_count=0,
            total_token_count=165,
        ),
    )
    client = FakeAnalyzerClient(response)
    analyzer = DocumentAnalyzer(client=client, model="gemini-2.5-flash")

    result = analyzer.analyze_text("Incident log text...")

    assert isinstance(result.analysis, DocumentAnalysis)
    assert result.analysis.summary == "Checkout latency spiked due to an unindexed query."
    assert result.analysis.tags == ["payments", "postgres", "incident"]
    assert result.analysis.priority == PriorityLevel.CRITICAL
    assert len(result.analysis.action_items) == 1
    assert result.analysis.action_items[0].task == "Add composite index on payment_intents"
    assert result.usage.total_tokens == 165
    assert "Document analysis usage ->" in caplog.text

    sent_config = client.models.calls[0]["config"]
    assert sent_config.response_mime_type == "application/json"
    assert sent_config.response_schema is DocumentAnalysis


def test_analyzer_rejects_invalid_schema_payload() -> None:
    bad_payload = {
        "summary": "Short summary",
        "tags": ["ops"],
        "priority": "urgent-ish",  # invalid enum value
        "action_items": [],
    }
    response = SimpleNamespace(
        parsed=None,
        text=json.dumps(bad_payload),
        usage_metadata=None,
    )
    analyzer = DocumentAnalyzer(client=FakeAnalyzerClient(response), model="gemini-2.5-flash")

    with pytest.raises(ValidationError):
        analyzer.analyze_text("Some document")


def test_analyzer_rejects_extra_fields_strictly() -> None:
    extra_payload = {
        "summary": "Valid summary",
        "tags": ["ops"],
        "priority": "low",
        "action_items": [],
        "unexpected_field": "should fail",
    }
    response = SimpleNamespace(
        parsed=extra_payload,
        text=json.dumps(extra_payload),
        usage_metadata=None,
    )
    analyzer = DocumentAnalyzer(client=FakeAnalyzerClient(response), model="gemini-2.5-flash")

    with pytest.raises(ValidationError):
        analyzer.analyze_text("Some document")


def test_analyzer_file_errors_and_success(tmp_path: Path) -> None:
    doc_file = tmp_path / "note.txt"
    doc_file.write_text("Upgrade database by Friday.", encoding="utf-8")

    valid_parsed = DocumentAnalysis(
        summary="Database upgrade scheduled for Friday.",
        tags=["database", "maintenance"],
        priority=PriorityLevel.MEDIUM,
        action_items=[],
    )
    response = SimpleNamespace(parsed=valid_parsed, text="", usage_metadata=None)
    analyzer = DocumentAnalyzer(client=FakeAnalyzerClient(response), model="gemini-2.5-flash")

    result = analyzer.analyze_file(doc_file)
    assert result.analysis.priority == PriorityLevel.MEDIUM

    missing_file = tmp_path / "missing.txt"
    with pytest.raises(FileNotFoundError):
        analyzer.analyze_file(missing_file)

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("   \n ", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        analyzer.analyze_file(empty_file)


def test_cli_missing_api_key_returns_exit_code_2(monkeypatch, tmp_path: Path, capsys) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=your_gemini_api_key_here\n", encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    exit_code = main(["--env-file", str(env_file), "analyze", "--text", "hello"])
    captured = capsys.readouterr()

    assert exit_code == 2
    assert "GEMINI_API_KEY" in captured.err
