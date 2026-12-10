from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from brie_rag.backends.interfaces import EntityExtractor, TextEmbedder
from brie_rag.schemas import Document, ExtractedEntity
from brie_rag.utils.text import extract_candidate_terms, normalize_text, tokenize_words


@dataclass
class HeuristicEntityExtractor(EntityExtractor):
    min_token_length: int = 3
    max_entities: int = 64

    @property
    def name(self) -> str:
        return "HeuristicEntityExtractor:v4-query-normalized"

    def _extract(self, text: str) -> list[ExtractedEntity]:
        terms = extract_candidate_terms(
            text=text,
            min_token_length=self.min_token_length,
            max_terms=self.max_entities,
        )
        entities: list[ExtractedEntity] = []
        for rank, term in enumerate(terms, start=1):
            entities.append(
                ExtractedEntity(
                    surface=term,
                    normalized=normalize_text(term),
                    kind="heuristic",
                    score=1.0 / float(rank),
                )
            )
        return entities

    def extract_document(self, document: Document) -> list[ExtractedEntity]:
        return self._extract(document.combined_text())

    def extract_query(self, query_text: str) -> list[ExtractedEntity]:
        return self._extract(query_text)


class HashingTextEmbedder(TextEmbedder):
    def __init__(self, dimension: int = 256):
        self._dimension = int(dimension)

    @property
    def dimension(self) -> int:
        return self._dimension

    def _token_index(self, token: str) -> tuple[int, float]:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], byteorder="big", signed=False) % self._dimension
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        return idx, sign

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            for token in tokenize_words(normalize_text(text)):
                idx, sign = self._token_index(token)
                out[row_idx, idx] += sign
            norm = np.linalg.norm(out[row_idx])
            if norm > 0:
                out[row_idx] /= norm
        return out
