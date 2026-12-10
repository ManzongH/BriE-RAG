from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np


def _validated_arrays(
    texts: np.ndarray,
    embeddings: np.ndarray,
    source: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    if texts.dtype.kind == "O" or embeddings.dtype.kind == "O":
        raise ValueError(f"{source}: object arrays are not allowed")
    if texts.dtype.kind != "U":
        raise ValueError(f"{source}: texts must be a Unicode array")
    if texts.ndim != 1:
        raise ValueError(f"{source}: texts must be one-dimensional")
    if embeddings.ndim != 2:
        raise ValueError(f"{source}: embeddings must be a two-dimensional matrix")
    if not len(texts) or embeddings.shape[1] == 0:
        raise ValueError(f"{source}: embedding bank must not be empty")
    if len(texts) != embeddings.shape[0]:
        raise ValueError(
            f"{source}: text count {len(texts)} does not match embedding rows {embeddings.shape[0]}"
        )

    normalized_texts = np.asarray([str(text) for text in texts], dtype=np.str_)
    if any(not text for text in normalized_texts.tolist()):
        raise ValueError(f"{source}: embedding texts must not be empty")
    if len(set(normalized_texts.tolist())) != len(normalized_texts):
        raise ValueError(f"{source}: duplicate texts are not allowed")

    normalized_embeddings = np.asarray(embeddings, dtype=np.float32)
    if not np.isfinite(normalized_embeddings).all():
        raise ValueError(f"{source}: embeddings must contain only finite values")
    return normalized_texts, normalized_embeddings


def save_embedding_bank(
    path: str | Path,
    embeddings_by_text: Mapping[str, np.ndarray],
) -> None:
    target = Path(path)
    texts = np.asarray([str(text) for text in embeddings_by_text], dtype=np.str_)
    rows = [np.asarray(row, dtype=np.float32) for row in embeddings_by_text.values()]
    if not rows:
        raise ValueError("embedding bank must not be empty")
    if any(row.ndim != 1 for row in rows):
        raise ValueError("each embedding must be one-dimensional")
    dimensions = {int(row.shape[0]) for row in rows}
    if len(dimensions) != 1:
        raise ValueError("all embeddings must have the same dimension")
    matrix = np.stack(rows, axis=0)
    texts, matrix = _validated_arrays(texts, matrix, target)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, texts=texts, embeddings=matrix)


def load_embedding_bank(path: str | Path) -> dict[str, np.ndarray]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Embedding bank does not exist: {source}")
    try:
        with np.load(source, allow_pickle=False) as payload:
            if "texts" not in payload or "embeddings" not in payload:
                raise ValueError(f"{source}: expected NPZ arrays 'texts' and 'embeddings'")
            texts = payload["texts"]
            embeddings = payload["embeddings"]
    except ValueError as exc:
        if "Object arrays cannot be loaded" in str(exc):
            raise ValueError(f"{source}: object arrays are not allowed") from exc
        raise

    texts, embeddings = _validated_arrays(texts, embeddings, source)
    return {
        text: embeddings[index].copy()
        for index, text in enumerate(texts.tolist())
    }


def load_torch_checkpoint(path: str | Path, trust_legacy: bool = False) -> dict[str, Any]:
    """Load a tensor-only checkpoint, requiring opt-in for unsafe legacy pickle loading."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Policy checkpoint does not exist: {source}")

    try:
        import torch
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Policy checkpoints require PyTorch. Install the 'brie-rag[policy]' extra."
        ) from exc

    try:
        checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    except TypeError as exc:
        if not trust_legacy:
            raise RuntimeError(
                "This PyTorch version cannot perform restricted checkpoint loading. "
                "Upgrade PyTorch or explicitly set trust_legacy=true for a trusted checkpoint."
            ) from exc
        checkpoint = torch.load(source, map_location="cpu")
    except Exception as exc:
        if not trust_legacy:
            raise ValueError(
                "Restricted checkpoint loading failed. Only set trust_legacy=true when the "
                "checkpoint source is trusted."
            ) from exc
        checkpoint = torch.load(source, map_location="cpu", weights_only=False)

    if not isinstance(checkpoint, dict):
        raise ValueError(f"{source}: checkpoint root must be a dictionary")
    if not isinstance(checkpoint.get("config"), dict):
        raise ValueError(f"{source}: checkpoint is missing dictionary field 'config'")
    if not isinstance(checkpoint.get("model_state_dict"), dict):
        raise ValueError(f"{source}: checkpoint is missing dictionary field 'model_state_dict'")
    return checkpoint
