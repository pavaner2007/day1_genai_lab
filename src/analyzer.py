"""Mode 2: Schema-Validated JSON Document Analyzer."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google.genai import types
from pydantic import ValidationError

from src.schemas import DocumentAnalysis, TokenUsage

logger = logging.getLogger(__name__)

ANALYZER_SYSTEM_INSTRUCTION = (
    "You are a precise structured document analyzer. "
    "Extract an executive summary, concise lowercase tags, an overall priority "
    "(low, medium, high, or critical), and concrete action items with owners "
    "and due dates when mentioned. Output strictly valid JSON matching the schema."
)


@dataclass(frozen=True)
class AnalysisResult:
    """Validated analysis payload paired with token usage metadata."""

    analysis: DocumentAnalysis
    usage: TokenUsage
    raw_text: str


class DocumentAnalyzer:
    """Extracts strictly schema-validated JSON insights from raw text or files."""

    def __init__(
        self,
        client: Any,
        model: str,
        temperature: float = 0.1,
    ) -> None:
        self._client = client
        self._model = model
        self._temperature = temperature

    def analyze_text(self, text: str) -> AnalysisResult:
        """Analyze raw text and return a strictly Pydantic-validated DocumentAnalysis."""
        cleaned_text = text.strip()
        if not cleaned_text:
            raise ValueError("Input document text cannot be empty.")

        prompt = (
            "Analyze the following document and extract:\n"
            "1. summary: concise executive summary\n"
            "2. tags: relevant lowercase topic tags\n"
            "3. priority: low, medium, high, or critical\n"
            "4. action_items: concrete follow-up tasks (with owner and due_date if present)\n\n"
            f"Document:\n\"\"\"\n{cleaned_text}\n\"\"\""
        )

        config = types.GenerateContentConfig(
            system_instruction=ANALYZER_SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=DocumentAnalysis,
            temperature=self._temperature,
        )

        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=config,
        )

        analysis = self._validate_response(response)
        usage = TokenUsage.from_usage_metadata(getattr(response, "usage_metadata", None))
        logger.info("Document analysis usage -> %s", usage.format_line())

        return AnalysisResult(
            analysis=analysis,
            usage=usage,
            raw_text=getattr(response, "text", None) or analysis.model_dump_json(),
        )

    def analyze_file(self, file_path: Path | str) -> AnalysisResult:
        """Read a UTF-8 text document from disk and analyze it."""
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Document file not found: {path}")

        content = path.read_text(encoding="utf-8")
        if not content.strip():
            raise ValueError(f"Document file is empty: {path}")

        logger.info("Analyzing document file: %s (%d chars)", path, len(content))
        return self.analyze_text(content)

    @staticmethod
    def _validate_response(response: Any) -> DocumentAnalysis:
        """Strictly validate model output into a DocumentAnalysis instance."""
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, DocumentAnalysis):
            return DocumentAnalysis.model_validate(parsed.model_dump(), extra="forbid")
        if isinstance(parsed, dict):
            return DocumentAnalysis.model_validate(parsed, extra="forbid")

        raw_text = (getattr(response, "text", None) or "").strip()
        if not raw_text:
            raise ValueError("Model returned an empty response instead of JSON.")

        try:
            return DocumentAnalysis.model_validate_json(raw_text, extra="forbid")
        except ValidationError:
            logger.error("Schema validation failed for raw payload: %s", raw_text)
            raise
