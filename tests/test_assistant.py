"""Unit tests for Mode 1: Multi-Turn Streaming Assistant."""

from __future__ import annotations

import io
import logging
from types import SimpleNamespace

import pytest

from src.assistant import StreamingAssistant, run_interactive_chat


class FakeChat:
    """In-memory fake matching google.genai.chats.Chat interface."""

    def __init__(self, scripted_turns: list[list[SimpleNamespace]]) -> None:
        self._scripted_turns = list(scripted_turns)
        self._history: list[SimpleNamespace] = []

    def send_message_stream(self, message: str):
        self._history.append(
            SimpleNamespace(role="user", parts=[SimpleNamespace(text=message)])
        )
        chunks = self._scripted_turns.pop(0)
        full_text = "".join(chunk.text for chunk in chunks if chunk.text)
        self._history.append(
            SimpleNamespace(role="model", parts=[SimpleNamespace(text=full_text)])
        )
        for chunk in chunks:
            yield chunk

    def get_history(self):
        return list(self._history)


class FakeClient:
    """In-memory fake GenAI client for StreamingAssistant tests."""

    def __init__(self, scripted_turns: list[list[SimpleNamespace]]) -> None:
        self.scripted_turns = scripted_turns
        self.created_calls: list[dict] = []
        self.chats = self

    def create(self, *, model: str, config=None, history=None):
        self.created_calls.append({"model": model, "config": config, "history": history})
        return FakeChat(self.scripted_turns)


def _usage(prompt: int, output: int, total: int, thoughts: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_token_count=prompt,
        candidates_token_count=output,
        thoughts_token_count=thoughts,
        total_token_count=total,
    )


def test_streaming_assistant_tracks_history_chunks_and_token_logs(caplog) -> None:
    caplog.set_level(logging.INFO)
    client = FakeClient(
        scripted_turns=[
            [
                SimpleNamespace(text="Hello ", usage_metadata=None),
                SimpleNamespace(text="world!", usage_metadata=_usage(10, 4, 14)),
            ],
            [
                SimpleNamespace(text="Turn 2 ", usage_metadata=None),
                SimpleNamespace(text="reply.", usage_metadata=_usage(18, 6, 24)),
            ],
        ]
    )
    assistant = StreamingAssistant(client=client, model="gemini-2.5-flash")

    streamed_1: list[str] = []
    reply_1, usage_1 = assistant.send_turn("Hi there", on_chunk=streamed_1.append)
    assert streamed_1 == ["Hello ", "world!"]
    assert reply_1 == "Hello world!"
    assert usage_1.total_tokens == 14

    streamed_2: list[str] = []
    reply_2, usage_2 = assistant.send_turn("Follow up", on_chunk=streamed_2.append)
    assert streamed_2 == ["Turn 2 ", "reply."]
    assert reply_2 == "Turn 2 reply."
    assert usage_2.total_tokens == 24

    assert assistant.turn_count == 2
    assert assistant.total_usage.prompt_tokens == 28
    assert assistant.total_usage.candidates_tokens == 10
    assert assistant.total_usage.total_tokens == 38

    history = assistant.get_history()
    assert len(history) == 4
    assert [entry.role for entry in history] == ["user", "model", "user", "model"]
    assert "Turn 1 usage ->" in caplog.text
    assert "Turn 2 usage ->" in caplog.text


def test_streaming_assistant_rejects_empty_message_and_resets() -> None:
    client = FakeClient(
        scripted_turns=[
            [SimpleNamespace(text="First", usage_metadata=_usage(5, 2, 7))],
            [],
        ]
    )
    assistant = StreamingAssistant(client=client, model="gemini-2.5-flash")

    with pytest.raises(ValueError, match="empty"):
        assistant.send_turn("   ")

    assistant.send_turn("Hello")
    assert assistant.turn_count == 1
    assistant.reset()
    assert assistant.turn_count == 0
    assert assistant.total_usage.total_tokens == 0
    assert assistant.get_history() == []


def test_interactive_chat_commands_and_streaming_output() -> None:
    client = FakeClient(
        scripted_turns=[
            [
                SimpleNamespace(text="Streaming ", usage_metadata=None),
                SimpleNamespace(text="answer.", usage_metadata=_usage(12, 5, 17)),
            ]
        ]
    )
    assistant = StreamingAssistant(client=client, model="gemini-2.5-flash")

    inputs = iter(["Explain RAG", "/history", "/usage", "/exit"])
    output = io.StringIO()

    run_interactive_chat(
        assistant=assistant,
        input_fn=lambda prompt: next(inputs),
        output_stream=output,
    )

    rendered = output.getvalue()
    assert "Assistant: Streaming answer." in rendered
    assert "[Tokens | Turn 1] prompt=12, output=5, total=17" in rendered
    assert "[Conversation History (2 messages)]" in rendered
    assert "[Session Usage] turns=1" in rendered
    assert "Goodbye! Session total tokens: 17" in rendered
