"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Runtime settings for PaperPilot."""

    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    chat_model: str = os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash")
    embed_model: str = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
    embed_dimensions: int = int(os.getenv("EMBED_DIMENSIONS", "768"))
    chroma_dir: Path = Path(os.getenv("CHROMA_DIR", "data/chroma_db"))
    uploads_dir: Path = Path(os.getenv("UPLOADS_DIR", "data/uploads"))
    chunk_size_words: int = int(os.getenv("CHUNK_SIZE_WORDS", "350"))
    chunk_overlap_words: int = int(os.getenv("CHUNK_OVERLAP_WORDS", "50"))
    top_k: int = int(os.getenv("TOP_K", "5"))
    max_agent_steps: int = int(os.getenv("MAX_AGENT_STEPS", "5"))


def get_settings() -> Settings:
    """Return freshly loaded settings."""
    load_dotenv(override=False)
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        chat_model=os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash"),
        embed_model=os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001"),
        embed_dimensions=int(os.getenv("EMBED_DIMENSIONS", "768")),
        chroma_dir=Path(os.getenv("CHROMA_DIR", "data/chroma_db")),
        uploads_dir=Path(os.getenv("UPLOADS_DIR", "data/uploads")),
        chunk_size_words=int(os.getenv("CHUNK_SIZE_WORDS", "350")),
        chunk_overlap_words=int(os.getenv("CHUNK_OVERLAP_WORDS", "50")),
        top_k=int(os.getenv("TOP_K", "5")),
        max_agent_steps=int(os.getenv("MAX_AGENT_STEPS", "5")),
    )
