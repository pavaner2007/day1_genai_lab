"""Mode 1: Multi-Turn Streaming Assistant with conversation history and token usage logging."""

from __future__ import annotations

import logging
import sys
from typing import Any, Callable, TextIO

from google.genai import types

from src.schemas import TokenUsage

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_INSTRUCTION = (
    "You are a concise, helpful AI engineering assistant. "
    "Answer clearly and remember context across turns."
)


class StreamingAssistant:
    """Manages a multi-turn Gemini chat session with token-by-token streaming."""

    def __init__(
        self,
        client: Any,
        model: str,
        system_instruction: str = DEFAULT_SYSTEM_INSTRUCTION,
        temperature: float | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._system_instruction = system_instruction
        self._temperature = temperature
        self.turn_count = 0
        self.total_usage = TokenUsage()
        self._chat = self._create_chat()

    def _build_config(self) -> types.GenerateContentConfig:
        config_kwargs: dict[str, Any] = {
            "system_instruction": self._system_instruction,
        }
        if self._temperature is not None:
            config_kwargs["temperature"] = self._temperature
        return types.GenerateContentConfig(**config_kwargs)

    def _create_chat(self) -> Any:
        return self._client.chats.create(
            model=self._model,
            config=self._build_config(),
        )

    def reset(self) -> None:
        """Reset conversation history and session token counters."""
        self._chat = self._create_chat()
        self.turn_count = 0
        self.total_usage = TokenUsage()
        logger.info("Chat session reset.")

    def get_history(self) -> list[Any]:
        """Return the underlying conversation history from the chat session."""
        return list(self._chat.get_history())

    def send_turn(
        self,
        user_message: str,
        on_chunk: Callable[[str], None] | None = None,
        on_complete: Callable[[], None] | None = None,
    ) -> tuple[str, TokenUsage]:
        """Send one user turn, stream response chunks, and log token usage."""
        prompt = user_message.strip()
        if not prompt:
            raise ValueError("Message cannot be empty.")

        chunks: list[str] = []
        turn_usage = TokenUsage()

        for chunk in self._chat.send_message_stream(prompt):
            text = getattr(chunk, "text", None)
            if text:
                chunks.append(text)
                if on_chunk is not None:
                    on_chunk(text)

            metadata = getattr(chunk, "usage_metadata", None)
            if metadata is not None:
                turn_usage = TokenUsage.from_usage_metadata(metadata)

        if on_complete is not None:
            on_complete()

        self.turn_count += 1
        self.total_usage = self.total_usage + turn_usage

        logger.info(
            "Turn %d usage -> %s | session total=%d",
            self.turn_count,
            turn_usage.format_line(),
            self.total_usage.total_tokens,
        )
        return "".join(chunks), turn_usage


def _extract_content_text(content: Any) -> str:
    """Extract readable text from a chat history Content entry."""
    parts = getattr(content, "parts", None) or []
    texts = [getattr(part, "text", "") for part in parts if getattr(part, "text", None)]
    return "".join(texts).strip()


def run_interactive_chat(
    assistant: StreamingAssistant,
    input_fn: Callable[[str], str] = input,
    output_stream: TextIO = sys.stdout,
) -> None:
    """Run an interactive multi-turn streaming chat loop in the terminal."""
    output_stream.write(
        "\n=== Mode 1: Multi-Turn Streaming Assistant ===\n"
        "Commands: /help, /history, /usage, /reset, /exit\n\n"
    )
    output_stream.flush()

    while True:
        try:
            user_input = input_fn("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            output_stream.write("\nExiting assistant.\n")
            output_stream.flush()
            break

        if not user_input:
            continue

        command = user_input.lower()
        if command in {"/exit", "/quit", "exit", "quit"}:
            output_stream.write(
                f"Goodbye! Session total tokens: {assistant.total_usage.total_tokens}\n"
            )
            output_stream.flush()
            break

        if command == "/help":
            output_stream.write(
                "Available commands:\n"
                "  /history  Show turns stored in conversation history\n"
                "  /usage    Show cumulative session token usage\n"
                "  /reset    Clear conversation history and counters\n"
                "  /exit     Quit the assistant\n\n"
            )
            output_stream.flush()
            continue

        if command == "/usage":
            output_stream.write(
                f"[Session Usage] turns={assistant.turn_count}, "
                f"{assistant.total_usage.format_line()}\n\n"
            )
            output_stream.flush()
            continue

        if command == "/reset":
            assistant.reset()
            output_stream.write("[Session reset: conversation history cleared]\n\n")
            output_stream.flush()
            continue

        if command == "/history":
            history = assistant.get_history()
            if not history:
                output_stream.write("[History is empty]\n\n")
            else:
                output_stream.write(f"[Conversation History ({len(history)} messages)]\n")
                for idx, item in enumerate(history, start=1):
                    role = getattr(item, "role", "unknown")
                    text = _extract_content_text(item)
                    preview = text if len(text) <= 120 else f"{text[:117]}..."
                    output_stream.write(f"  {idx}. {role}: {preview}\n")
                output_stream.write("\n")
            output_stream.flush()
            continue

        output_stream.write("Assistant: ")
        output_stream.flush()

        def _stream_chunk(piece: str) -> None:
            output_stream.write(piece)
            output_stream.flush()

        def _finish_stream() -> None:
            output_stream.write("\n")
            output_stream.flush()

        try:
            _, usage = assistant.send_turn(
                user_input,
                on_chunk=_stream_chunk,
                on_complete=_finish_stream,
            )
        except Exception as exc:
            output_stream.write(f"\n[Error] Failed to stream response: {exc}\n\n")
            output_stream.flush()
            continue

        output_stream.write(
            f"[Tokens | Turn {assistant.turn_count}] {usage.format_line()} "
            f"| session_total={assistant.total_usage.total_tokens}\n\n"
        )
        output_stream.flush()
