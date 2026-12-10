from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence, Tuple

from brie_rag.schemas import DocumentGraphStore, doc_node_id, entity_node_id


def stable_hash(*parts: Any, length: int = 16) -> str:
    """Return a deterministic short SHA256 hash for content-addressed item ids."""

    payload = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return digest[:length] if length and length > 0 else digest


def scoped_item_uid(item_type: str, dataset_name: str | None, local_id: str) -> str:
    return f"{item_type}::{dataset_name or ''}::{local_id}"


def _doc_type_value(value: Any) -> str:
    if value is None:
        return ""
    enum_value = getattr(value, "value", None)
    if enum_value is not None:
        return str(enum_value)
    return str(value)


def document_state_item(
    doc_id: str,
    store: DocumentGraphStore | None = None,
    dataset_name: str | None = "",
) -> dict[str, Any]:
    """Build a JSON-serializable document item for policy state embeddings."""

    doc_key = str(doc_id)
    document = None
    documents = getattr(store, "documents", None) if store is not None else None
    if isinstance(documents, dict):
        document = documents.get(doc_key)

    title = str(getattr(document, "title", "") or "")
    text = str(getattr(document, "text", "") or "")
    metadata = dict(getattr(document, "metadata", {}) or {}) if document is not None else {}
    doc_type = ""
    document_types = getattr(store, "document_types", None) if store is not None else None
    if isinstance(document_types, dict):
        doc_type = _doc_type_value(document_types.get(doc_key))

    fingerprint = stable_hash({"id": doc_key, "title": title, "text": text, "doc_type": doc_type})
    return {
        "id": doc_key,
        "uid": scoped_item_uid("doc", dataset_name, doc_key),
        "node_id": doc_node_id(doc_key),
        "dataset": dataset_name or "",
        "fingerprint": f"doc_fp::{fingerprint}",
        "title": title,
        "text": text,
        "doc_type": doc_type,
        "metadata": metadata,
    }


def entity_state_item(
    entity_id: str,
    store: DocumentGraphStore | None = None,
    dataset_name: str | None = "",
) -> dict[str, Any]:
    """Build a JSON-serializable entity item for policy state embeddings."""

    entity_key = str(entity_id)
    entity = None
    entity_nodes = getattr(store, "entity_nodes", None) if store is not None else None
    if isinstance(entity_nodes, dict):
        entity = entity_nodes.get(entity_key)

    metadata = dict(getattr(entity, "metadata", {}) or {}) if entity is not None else {}
    category = str(metadata.pop("category", "") or "")
    type_name = str(metadata.pop("type", "") or "")
    description = str(metadata.pop("description", "") or "")
    surface = str(getattr(entity, "surface", "") or entity_key)
    normalized = str(getattr(entity, "normalized", "") or entity_key)
    kind = str(getattr(entity, "kind", "") or "")

    doc_freq = getattr(entity, "doc_freq", None)
    if doc_freq is None and store is not None:
        doc_freq = getattr(store, "entity_doc_freq", {}).get(entity_key)
    idf = getattr(entity, "idf", None)
    if idf is None and store is not None:
        idf = getattr(store, "entity_idf", {}).get(entity_key)

    semantic_payload = {
        "normalized": normalized,
        "kind": kind,
        "category": category,
        "type": type_name,
        "description": description,
    }
    fingerprint_payload = {
        "surface": surface,
        **semantic_payload,
    }
    return {
        "id": entity_key,
        "uid": scoped_item_uid("entity", dataset_name, entity_key),
        "node_id": entity_node_id(entity_key),
        "dataset": dataset_name or "",
        "semantic_id": f"entity_sem::{stable_hash(semantic_payload)}",
        "fingerprint": f"entity_fp::{stable_hash(fingerprint_payload)}",
        "surface": surface,
        "normalized": normalized,
        "kind": kind,
        "category": category,
        "type": type_name,
        "description": description,
        "doc_freq": int(doc_freq or 0),
        "idf": float(idf or 0.0),
        "metadata": metadata,
    }


def doc_item_to_text(item: Mapping[str, Any] | None, mode: str = "title_text") -> str:
    """Format a document JSON item into the exact text embedded by the policy."""

    if not item:
        return ""
    if mode != "title_text":
        raise ValueError(f"Unsupported doc item text mode: {mode}")
    title = str(item.get("title", "") or "")
    text = str(item.get("text", "") or "")
    if title and text:
        return f"{title}\n{text}"
    return title or text or str(item.get("id", "") or "")


def entity_item_to_text(
    item: Mapping[str, Any] | None,
    mode: str = "surface_type_description",
) -> str:
    """Format an entity JSON item into the exact text embedded by the policy."""

    if not item:
        return ""
    if mode != "surface_type_description":
        raise ValueError(f"Unsupported entity item text mode: {mode}")

    surface = str(item.get("surface", "") or item.get("id", "") or "")
    lines = [surface] if surface else []
    for label, key in (
        ("Kind", "kind"),
        ("Category", "category"),
        ("Type", "type"),
        ("Description", "description"),
    ):
        value = str(item.get(key, "") or "")
        if value:
            lines.append(f"{label}: {value}")
    return "\n".join(lines) or str(item.get("id", "") or "")


def document_state_text(doc_id: str, store: DocumentGraphStore | None = None) -> str:
    """Return full ``title + "\n" + text`` content for policy state embeddings."""

    return doc_item_to_text(document_state_item(doc_id, store))


def path_doc_state_texts(
    path_history: Sequence[Tuple[str, str]],
    store: DocumentGraphStore | None = None,
) -> list[str]:
    return [document_state_text(doc_id, store) for doc_id, _ in path_history]


def path_doc_state_items(
    path_history: Sequence[Tuple[str, str]],
    store: DocumentGraphStore | None = None,
    dataset_name: str | None = "",
) -> list[dict[str, Any]]:
    return [document_state_item(doc_id, store, dataset_name) for doc_id, _ in path_history]


def path_entity_state_items(
    path_history: Sequence[Tuple[str, str]],
    store: DocumentGraphStore | None = None,
    dataset_name: str | None = "",
) -> list[dict[str, Any]]:
    return [entity_state_item(entity_id, store, dataset_name) for _, entity_id in path_history]


def entity_state_text(entity_id: str, store: DocumentGraphStore | None = None) -> str:
    return entity_item_to_text(entity_state_item(entity_id, store))


def path_entity_state_texts(
    path_history: Sequence[Tuple[str, str]],
    store: DocumentGraphStore | None = None,
) -> list[str]:
    return [entity_state_text(entity_id, store) for _, entity_id in path_history]


def example_current_doc_state_text(example: object) -> str:
    item = getattr(example, "current_doc_item", None)
    if item:
        return doc_item_to_text(item)
    text = getattr(example, "current_doc_text", None)
    if text:
        return str(text)
    return str(getattr(example, "current_doc_id", ""))


def example_path_doc_state_texts(example: object, max_history_len: int | None = None) -> list[str]:
    path_history = list(getattr(example, "path_history", []) or [])
    doc_items = list(getattr(example, "path_history_doc_items", []) or [])
    if doc_items and len(doc_items) == len(path_history):
        resolved = [doc_item_to_text(item) for item in doc_items]
    else:
        doc_texts = list(getattr(example, "path_history_doc_texts", []) or [])
        if doc_texts and len(doc_texts) == len(path_history):
            resolved = [str(text) for text in doc_texts]
        else:
            resolved = [str(doc_id) for doc_id, _ in path_history]
    if max_history_len is not None:
        return resolved[-int(max_history_len):]
    return resolved


def example_candidate_entity_state_texts(example: object) -> list[str]:
    candidates = list(getattr(example, "candidate_entities", []) or [])
    items = list(getattr(example, "candidate_entity_items", []) or [])
    if items and len(items) == len(candidates):
        return [entity_item_to_text(item) for item in items]
    return [str(entity_id) for entity_id in candidates]


def example_path_entity_state_texts(example: object, max_history_len: int | None = None) -> list[str]:
    path_history = list(getattr(example, "path_history", []) or [])
    entity_items = list(getattr(example, "path_history_entity_items", []) or [])
    if entity_items and len(entity_items) == len(path_history):
        resolved = [entity_item_to_text(item) for item in entity_items]
    else:
        resolved = [str(entity_id) for _, entity_id in path_history]
    if max_history_len is not None:
        return resolved[-int(max_history_len):]
    return resolved


def request_current_doc_state_text(request: Mapping[str, Any]) -> str:
    item = request.get("current_doc_item")
    if item:
        return doc_item_to_text(item)
    return str(request.get("current_doc_text") or request.get("current_doc_id", ""))


def request_candidate_entity_state_texts(request: Mapping[str, Any]) -> list[str]:
    candidates = list(request.get("candidate_entities") or [])
    items = list(request.get("candidate_entity_items") or [])
    if items and len(items) == len(candidates):
        return [entity_item_to_text(item) for item in items]
    return [str(entity) for entity in candidates]


def request_path_entity_state_texts(
    path_history: Sequence[Tuple[str, str]],
    path_entity_items: Sequence[Mapping[str, Any]] | None = None,
    max_history_len: int | None = None,
) -> list[str]:
    history = list(path_history or [])
    items = list(path_entity_items or [])
    if items and len(items) == len(history):
        resolved = [entity_item_to_text(item) for item in items]
    else:
        resolved = [str(entity_id) for _, entity_id in history]
    if max_history_len is not None:
        return resolved[-int(max_history_len):]
    return resolved


def request_path_doc_state_texts(
    path_history: Sequence[Tuple[str, str]],
    path_doc_texts: Sequence[str] | None,
    max_history_len: int | None = None,
    path_doc_items: Sequence[Mapping[str, Any]] | None = None,
) -> list[str]:
    history = list(path_history or [])
    items = list(path_doc_items or [])
    if items and len(items) == len(history):
        resolved = [doc_item_to_text(item) for item in items]
    else:
        provided = list(path_doc_texts or [])
        if provided and len(provided) == len(history):
            resolved = [str(text) for text in provided]
        else:
            resolved = [str(doc_id) for doc_id, _ in history]
    if max_history_len is not None:
        return resolved[-int(max_history_len):]
    return resolved
