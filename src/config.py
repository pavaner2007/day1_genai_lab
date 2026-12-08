"""Configuration loader and Gemini client factory."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from google import genai

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_CHROMA_DIR = ".chroma_db"
PLACEHOLDER_KEY = "your_gemini_api_key_here"


class ConfigurationError(RuntimeError):
    """Raised when required configuration or API credentials are missing."""


@dataclass(frozen=True)
class AppConfig:
    """Application runtime settings loaded from environment variables."""

    api_key: str
    model: str = DEFAULT_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    chroma_dir: str = DEFAULT_CHROMA_DIR
    log_level: str = "INFO"


def load_config(env_path: Path | str | None = None) -> AppConfig:
    """Load environment variables from `.env` and validate required settings."""
    if env_path is not None:
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == PLACEHOLDER_KEY:
        raise ConfigurationError(
            "GEMINI_API_KEY is missing or still set to the placeholder value. "
            "Set a valid key in your .env file or environment variables."
        )

    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    embedding_model = (
        os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
        or DEFAULT_EMBEDDING_MODEL
    )
    chroma_dir = os.getenv("CHROMA_DB_DIR", DEFAULT_CHROMA_DIR).strip() or DEFAULT_CHROMA_DIR
    log_level = os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO"
    return AppConfig(
        api_key=api_key,
        model=model,
        embedding_model=embedding_model,
        chroma_dir=chroma_dir,
        log_level=log_level,
    )


def create_client(config: AppConfig) -> genai.Client:
    """Instantiate a configured Google GenAI client."""
    return genai.Client(api_key=config.api_key)


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging format for CLI runs."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    if numeric_level > logging.DEBUG:
        for noisy_logger in (
            "google_genai",
            "httpx2",
            "httpcore2",
            "httpx",
            "httpcore",
            "chromadb",
            "urllib3",
        ):
            logging.getLogger(noisy_logger).setLevel(logging.WARNING)
