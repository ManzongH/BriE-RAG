from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from brie_rag.schemas import Document, ExtractedEntity


class EntityExtractor(ABC):
    @property
    def name(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    def extract_document(self, document: Document) -> list[ExtractedEntity]:
        raise NotImplementedError

    @abstractmethod
    def extract_query(self, query_text: str) -> list[ExtractedEntity]:
        raise NotImplementedError


class TextEmbedder(ABC):
    @property
    @abstractmethod
    def dimension(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError
