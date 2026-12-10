from __future__ import annotations

from typing import Iterable, Mapping, Sequence

from brie_rag.schemas import DocumentGraphStore, RetrievedPath, is_doc_node


def format_path(path: RetrievedPath, store: DocumentGraphStore) -> str:
    pieces: list[str] = []
    for node_id in path.node_ids:
        raw_id = store.unwrap_node_id(node_id)
        if is_doc_node(node_id):
            document = store.documents.get(raw_id)
            pieces.append(document.title if document is not None else raw_id)
        else:
            entity = store.entity_nodes.get(raw_id)
            pieces.append(f"[{entity.surface if entity is not None else raw_id}]")
    return " -> ".join(pieces) if pieces else "(empty path)"


def format_paths_for_reader(
    paths: Iterable[RetrievedPath],
    store: DocumentGraphStore,
) -> str:
    return "\n".join(
        f"Path {rank}: {format_path(path, store)} (score={path.score:.4f})"
        for rank, path in enumerate(paths, start=1)
    )


def format_documents_for_reader(
    documents: Sequence[Mapping[str, str]],
    max_chars: int,
) -> tuple[str, list[str]]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    blocks: list[str] = []
    used_doc_ids: list[str] = []
    consumed = 0
    for rank, document in enumerate(documents, start=1):
        doc_id = str(document.get("id", ""))
        title = str(document.get("title", ""))
        context = str(document.get("context", ""))
        header = f"[Document {rank}]\nTitle: {title}\nContent: "
        remaining = max_chars - consumed
        if remaining <= len(header):
            break
        block = header + context[: remaining - len(header)]
        blocks.append(block)
        used_doc_ids.append(doc_id)
        consumed += len(block) + 2
        if consumed >= max_chars:
            break
    return "\n\n".join(blocks), used_doc_ids
