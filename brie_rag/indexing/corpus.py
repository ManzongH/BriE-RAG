from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import List

from brie_rag.schemas import Document
from brie_rag.utils.io import read_jsonl, stable_id


def _resolve_text(row: dict) -> str:
    return row.get("context") or row.get("text") or row.get("abstract") or ""


def load_corpus_jsonl(path: str | Path) -> List[Document]:
    rows = read_jsonl(path)
    documents: List[Document] = []
    raw_id_counts = Counter(
        str(row.get("id"))
        for row in rows
        if row.get("id") is not None
    )
    assigned_doc_ids = set()
    for row in rows:
        title = row.get("title", "") or ""
        text = _resolve_text(row)
        raw_id = row.get("id")
        if raw_id is not None and raw_id_counts.get(str(raw_id), 0) == 1:
            doc_id = str(raw_id)
        else:
            doc_id = stable_id(str(raw_id or ""), title, text, prefix="doc")
        if doc_id in assigned_doc_ids:
            duplicate_index = 1
            candidate = f"{doc_id}-dup{duplicate_index}"
            while candidate in assigned_doc_ids:
                duplicate_index += 1
                candidate = f"{doc_id}-dup{duplicate_index}"
            doc_id = candidate
        metadata = {key: value for key, value in row.items() if key not in {"id", "title", "context", "text", "abstract"}}
        if raw_id is not None:
            metadata.setdefault("source_id", raw_id)
        documents.append(
            Document(
                doc_id=doc_id,
                title=title,
                text=text,
                metadata=metadata,
            )
        )
        assigned_doc_ids.add(doc_id)
    return documents
