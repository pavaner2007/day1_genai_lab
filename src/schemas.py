"""Pydantic schemas for structured document analysis and token usage tracking."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PriorityLevel(str, Enum):
    """Normalized priority levels for analyzed documents."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ActionItem(BaseModel):
    """A single actionable follow-up extracted from a document."""

    model_config = ConfigDict(extra="forbid")

    task: str = Field(..., min_length=1, description="Clear description of the action item.")
    owner: str | None = Field(
        default=None,
        description="Person or team responsible for completing the action, if mentioned.",
    )
    due_date: str | None = Field(
        default=None,
        description="Target due date or timeframe if specified in the document.",
    )

    @field_validator("task")
    @classmethod
    def _validate_task(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Action item task cannot be blank.")
        return cleaned


class DocumentAnalysis(BaseModel):
    """Strictly validated JSON payload extracted from raw text or documents."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(
        ...,
        min_length=1,
        description="Concise executive summary capturing the core message of the document.",
    )
    tags: list[str] = Field(
        ...,
        min_length=1,
        description="Concise lowercase topic or category tags (1-8 items).",
    )
    priority: PriorityLevel = Field(
        ...,
        description="Overall urgency/priority inferred from the document: low, medium, high, or critical.",
    )
    action_items: list[ActionItem] = Field(
        default_factory=list,
        description="Concrete next steps or follow-ups extracted from the document.",
    )

    @field_validator("summary")
    @classmethod
    def _validate_summary(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Summary cannot be blank.")
        return cleaned

    @field_validator("tags")
    @classmethod
    def _validate_tags(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in values:
            tag = raw.strip().lower()
            if tag and tag not in seen:
                seen.add(tag)
                cleaned.append(tag)
        if not cleaned:
            raise ValueError("At least one non-empty tag is required.")
        return cleaned


class TokenUsage(BaseModel):
    """Token consumption metrics for a single model turn or call."""

    prompt_tokens: int = 0
    candidates_tokens: int = 0
    thoughts_tokens: int = 0
    total_tokens: int = 0

    @classmethod
    def from_usage_metadata(cls, metadata: Any) -> "TokenUsage":
        """Build TokenUsage safely from a Google GenAI usage_metadata object."""
        if metadata is None:
            return cls()
        prompt = getattr(metadata, "prompt_token_count", None) or 0
        candidates = getattr(metadata, "candidates_token_count", None) or 0
        thoughts = getattr(metadata, "thoughts_token_count", None) or 0
        total = getattr(metadata, "total_token_count", None) or (prompt + candidates + thoughts)
        return cls(
            prompt_tokens=int(prompt),
            candidates_tokens=int(candidates),
            thoughts_tokens=int(thoughts),
            total_tokens=int(total),
        )

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            candidates_tokens=self.candidates_tokens + other.candidates_tokens,
            thoughts_tokens=self.thoughts_tokens + other.thoughts_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )

    def format_line(self) -> str:
        """Render a concise human-readable token usage summary."""
        parts = [
            f"prompt={self.prompt_tokens}",
            f"output={self.candidates_tokens}",
        ]
        if self.thoughts_tokens:
            parts.append(f"thoughts={self.thoughts_tokens}")
        parts.append(f"total={self.total_tokens}")
        return ", ".join(parts)
