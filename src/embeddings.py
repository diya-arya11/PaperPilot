"""Embedding providers using Gemini API and a deterministic offline test embedder."""

from __future__ import annotations

import hashlib
import math
import re
import time
from typing import Any, Protocol

from google import genai
from google.genai import errors, types


class Embedder(Protocol):
    """Protocol implemented by all embedding backends."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document passages for indexing."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""
        ...


class GeminiEmbedder:
    """Generates dense embeddings via Google Gemini (`gemini-embedding-001`)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        dimensions: int = 768,
        batch_size: int = 25,
        max_retries: int = 6,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiEmbedder.")
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.max_retries = max_retries

    def _embed_with_retry(self, contents: Any, config: types.EmbedContentConfig) -> Any:
        """Call embed_content with automatic backoff on free-tier 429 rate limits."""
        for attempt in range(self.max_retries + 1):
            try:
                return self.client.models.embed_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
            except errors.ClientError as exc:
                msg = str(exc)
                if "429" not in msg and "RESOURCE_EXHAUSTED" not in msg:
                    raise
                if attempt >= self.max_retries:
                    raise
                match = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, flags=re.IGNORECASE)
                wait_seconds = float(match.group(1)) + 2.0 if match else min(65.0, 20.0 * (attempt + 1))
                time.sleep(wait_seconds)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Batch-embed document chunks using RETRIEVAL_DOCUMENT task type."""
        if not texts:
            return []

        vectors: list[list[float]] = []
        config = types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=self.dimensions,
        )
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = self._embed_with_retry(contents=batch, config=config)
            vectors.extend(list(item.values) for item in response.embeddings)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query using RETRIEVAL_QUERY task type."""
        response = self._embed_with_retry(
            contents=text,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=self.dimensions,
            ),
        )
        return list(response.embeddings[0].values)


class DeterministicTestEmbedder:
    """Offline hashed-token embedder for fast unit tests without API calls."""

    def __init__(self, dimensions: int = 128) -> None:
        self.dimensions = dimensions

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)
