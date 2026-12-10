from __future__ import annotations

import json
import time
from typing import Any, Sequence

import numpy as np

from brie_rag.backends.heuristic import HeuristicEntityExtractor
from brie_rag.backends.interfaces import EntityExtractor, TextEmbedder
from brie_rag.schemas import Document, ExtractedEntity
from brie_rag.services import ServiceConfig
from brie_rag.utils.text import normalize_text


def _openai_client(service: ServiceConfig, timeout: float):
    try:
        from openai import OpenAI
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "OpenAI-compatible backends require the 'brie-rag[llm]' extra."
        ) from exc
    return OpenAI(
        api_key=service.api_key,
        base_url=service.base_url,
        timeout=float(timeout),
        max_retries=0,
    )


def _normalize_embeddings(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms > 0.0, norms, 1.0)


class OpenAICompatibleTextEmbedder(TextEmbedder):
    def __init__(
        self,
        service: ServiceConfig,
        batch_size: int = 64,
        timeout_sec: float = 60.0,
        max_retries: int = 5,
        retry_backoff: float = 1.5,
        client: Any | None = None,
    ) -> None:
        self.service = service
        self.batch_size = max(1, int(batch_size))
        self.timeout_sec = float(timeout_sec)
        self.max_retries = max(1, int(max_retries))
        self.retry_backoff = float(retry_backoff)
        self.client = client or _openai_client(service, self.timeout_sec)
        self._dimension: int | None = None
        self._cache: dict[str, np.ndarray] = {}

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self.embed_texts(["dimension probe"])
        return int(self._dimension or 0)

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = self.client.embeddings.create(
                    model=self.service.model,
                    input=texts,
                    timeout=self.timeout_sec,
                )
                vectors = np.asarray(
                    [item.embedding for item in response.data],
                    dtype=np.float32,
                )
                if vectors.ndim != 2 or vectors.shape[0] != len(texts):
                    raise RuntimeError(f"Unexpected embedding response shape: {vectors.shape}")
                return _normalize_embeddings(vectors).astype(np.float32, copy=False)
            except Exception as exc:  # pragma: no cover - external service branch
                last_error = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(self.retry_backoff ** attempt)
        raise RuntimeError(f"Embedding request failed after retries: {last_error}") from last_error

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        normalized = [str(text or "").strip() for text in texts]
        if not normalized:
            return np.zeros((0, int(self._dimension or 0)), dtype=np.float32)
        missing = list(dict.fromkeys(text for text in normalized if text and text not in self._cache))
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start : start + self.batch_size]
            vectors = self._embed_batch(batch)
            if self._dimension is None:
                self._dimension = int(vectors.shape[1])
            if vectors.shape[1] != self._dimension:
                raise RuntimeError(
                    f"Embedding dimension changed from {self._dimension} to {vectors.shape[1]}"
                )
            self._cache.update({text: vector for text, vector in zip(batch, vectors)})
        if self._dimension is None:
            probe = self._embed_batch([" "])
            self._dimension = int(probe.shape[1])
        rows = [
            self._cache[text] if text else np.zeros(self._dimension, dtype=np.float32)
            for text in normalized
        ]
        return np.stack(rows, axis=0).astype(np.float32, copy=False)


def _parse_json_entities(content: str, max_entities: int) -> list[ExtractedEntity]:
    text = str(content or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]).strip()
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end < start:
        raise ValueError("Entity response does not contain a JSON array")
    payload = json.loads(text[start : end + 1])
    if not isinstance(payload, list):
        raise ValueError("Entity response root must be a JSON array")
    entities: list[ExtractedEntity] = []
    seen: set[str] = set()
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            continue
        surface = str(item.get("surface", "")).strip()
        normalized = normalize_text(surface)
        if not normalized or normalized in seen:
            continue
        entities.append(
            ExtractedEntity(
                surface=surface,
                normalized=normalized,
                kind=str(item.get("type", "entity") or "entity"),
                score=1.0 / float(index + 1),
                metadata={
                    "backend": "openai-compatible",
                    "description": str(item.get("description", "")),
                },
            )
        )
        seen.add(normalized)
        if len(entities) >= max(1, int(max_entities)):
            break
    return entities


class OpenAICompatibleEntityExtractor(EntityExtractor):
    def __init__(
        self,
        service: ServiceConfig,
        max_document_entities: int = 24,
        max_query_entities: int = 8,
        max_input_chars: int = 6000,
        timeout_sec: float = 90.0,
        max_retries: int = 3,
        temperature: float = 0.0,
        parallel_workers: int = 1,
        allow_heuristic_fallback: bool = False,
        client: Any | None = None,
    ) -> None:
        self.service = service
        self.max_document_entities = int(max_document_entities)
        self.max_query_entities = int(max_query_entities)
        self.max_input_chars = int(max_input_chars)
        self.timeout_sec = float(timeout_sec)
        self.max_retries = max(1, int(max_retries))
        self.temperature = float(temperature)
        self.parallel_workers = max(1, int(parallel_workers))
        self.allow_heuristic_fallback = bool(allow_heuristic_fallback)
        self.client = client or _openai_client(service, self.timeout_sec)
        self._fallback = HeuristicEntityExtractor()

    @property
    def name(self) -> str:
        return f"openai-compatible:{self.service.model}"

    def document_parallelism(self) -> int:
        return self.parallel_workers

    def _extract(self, text: str, item_type: str, limit: int) -> list[ExtractedEntity]:
        prompt = (
            "Extract retrieval anchor entities from the input. Return only a JSON array. "
            "Each item must contain surface, type, and description. "
            f"Return at most {limit} items.\n\nInput type: {item_type}\nInput:\n"
            + text[: self.max_input_chars]
        )
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                kwargs = {
                    "model": self.service.model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You extract entities for a relation-free entity-document graph.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": self.temperature,
                    "timeout": self.timeout_sec,
                }
                if self.service.extra_body:
                    kwargs["extra_body"] = self.service.extra_body
                response = self.client.chat.completions.create(**kwargs)
                content = response.choices[0].message.content
                return _parse_json_entities(str(content or ""), limit)
            except Exception as exc:  # pragma: no cover - external service branch
                last_error = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(1.5 ** attempt)
        raise RuntimeError(f"Entity extraction failed after retries: {last_error}") from last_error

    def extract_document(self, document: Document) -> list[ExtractedEntity]:
        try:
            return self._extract(
                document.combined_text(),
                "document",
                self.max_document_entities,
            )
        except Exception:
            if not self.allow_heuristic_fallback:
                raise
            return self._fallback.extract_document(document)

    def extract_query(self, query_text: str) -> list[ExtractedEntity]:
        try:
            return self._extract(query_text, "query", self.max_query_entities)
        except Exception:
            if not self.allow_heuristic_fallback:
                raise
            return self._fallback.extract_query(query_text)
