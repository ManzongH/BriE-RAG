from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List

from brie_rag.schemas import Document, DocumentGraphStore, ExtractedEntity


def _entity_to_dict(entity: ExtractedEntity) -> Dict[str, Any]:
    return {
        "surface": entity.surface,
        "normalized": entity.normalized,
        "kind": entity.kind,
        "score": entity.score,
        "metadata": entity.metadata,
    }


def _document_to_dict(document: Document) -> Dict[str, Any]:
    return {
        "id": document.doc_id,
        "title": document.title,
        "text": document.text,
        "metadata": document.metadata,
        "entities": [_entity_to_dict(entity) for entity in document.entities],
    }


def save_graph_store(path: str | Path, store: DocumentGraphStore) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        pickle.dump(store, handle)


def load_graph_store(path: str | Path) -> DocumentGraphStore:
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def write_annotated_documents(path: str | Path, documents: List[Document]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for document in documents:
            handle.write(json.dumps(_document_to_dict(document), ensure_ascii=False) + "\n")
