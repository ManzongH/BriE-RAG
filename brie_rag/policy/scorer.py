from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import torch

from brie_rag.policy.artifacts import load_torch_checkpoint
from brie_rag.policy.model import PrecomputedTransitionPolicyNetwork
from brie_rag.retrieval.policy_state import (
    doc_item_to_text,
    entity_item_to_text,
    request_current_doc_state_text,
    request_path_doc_state_texts,
    request_path_entity_state_texts,
)


def transition_action_key(entity_id: str, next_doc_id: str) -> str:
    return f"{entity_id}\t{next_doc_id}"


def _resolve_embedding_path(
    checkpoint_path: Path,
    checkpoint_config: dict,
    explicit_path: str | Path | None,
) -> Path:
    if explicit_path is not None:
        return Path(explicit_path)
    configured = checkpoint_config.get("embedding_path") or checkpoint_config.get("precomputed_path")
    if not configured:
        raise ValueError(
            "policy_embedding_path is required when the checkpoint has no embedding_path metadata"
        )
    candidate = Path(str(configured))
    return candidate if candidate.is_absolute() else checkpoint_path.parent / candidate


class PairActionPolicyScorer:
    def __init__(
        self,
        checkpoint_path: str | Path,
        embedding_path: str | Path | None = None,
        device: str | None = None,
        embedding_bank_device: str | None = None,
        trust_legacy: bool = False,
        batch_size: int = 32,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        checkpoint = load_torch_checkpoint(self.checkpoint_path, trust_legacy=trust_legacy)
        config = checkpoint["config"]
        self.embedding_path = _resolve_embedding_path(
            self.checkpoint_path,
            config,
            embedding_path,
        )
        if not self.embedding_path.is_file():
            raise FileNotFoundError(f"Embedding bank does not exist: {self.embedding_path}")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = max(1, int(batch_size))
        self.action_doc_text_char_limit = int(config.get("action_doc_text_char_limit", 800))
        self.model = PrecomputedTransitionPolicyNetwork(
            embedding_path=self.embedding_path,
            hidden_dim=int(config.get("hidden_dim", 512)),
            num_heads=int(config.get("num_heads", 8)),
            dropout=0.0,
            action_doc_scale=float(config.get("action_doc_scale", 0.3)),
            device=self.device,
            embedding_bank_device=embedding_bank_device,
        ).to(self.device)
        expected_dim = config.get("embedding_dim")
        if expected_dim is not None and int(expected_dim) != self.model.embedding_dim:
            raise ValueError(
                "Embedding dimension mismatch: "
                f"bank has {self.model.embedding_dim}, checkpoint expects {int(expected_dim)}"
            )
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.eval()
        self.checkpoint_config = dict(config)

    def score_action_batches(self, requests: List[dict]) -> List[Dict[str, float]]:
        results: List[Dict[str, float]] = [{} for _ in requests]
        nonempty = [
            (index, request)
            for index, request in enumerate(requests)
            if request.get("candidate_actions")
        ]
        for start in range(0, len(nonempty), self.batch_size):
            chunk = nonempty[start : start + self.batch_size]
            query_texts: List[str] = []
            current_doc_texts: List[str] = []
            candidate_entity_texts: List[List[str]] = []
            candidate_next_doc_texts: List[List[str]] = []
            path_doc_texts: List[List[str]] = []
            path_entity_texts: List[List[str]] = []

            for _, request in chunk:
                actions = list(request.get("candidate_actions") or [])
                query_texts.append(str(request.get("query_text", "")))
                current_doc_texts.append(request_current_doc_state_text(request))
                candidate_entity_texts.append(
                    [
                        entity_item_to_text(action.get("entity_item"))
                        if action.get("entity_item")
                        else str(action.get("entity_id", ""))
                        for action in actions
                    ]
                )
                candidate_next_doc_texts.append(
                    [
                        (
                            doc_item_to_text(action.get("next_doc_item"))
                            if action.get("next_doc_item")
                            else str(action.get("next_doc_id", ""))
                        )[: self.action_doc_text_char_limit]
                        for action in actions
                    ]
                )
                history = list(request.get("path_history") or [])
                path_doc_texts.append(
                    request_path_doc_state_texts(
                        history,
                        request.get("path_doc_texts"),
                        max_history_len=5,
                        path_doc_items=request.get("path_doc_items"),
                    )
                )
                path_entity_texts.append(
                    request_path_entity_state_texts(
                        history,
                        request.get("path_entity_items"),
                        max_history_len=5,
                    )
                )

            with torch.inference_mode():
                score_tensor = self.model(
                    query_texts=query_texts,
                    current_doc_texts=current_doc_texts,
                    candidate_entity_texts=candidate_entity_texts,
                    candidate_next_doc_texts=candidate_next_doc_texts,
                    path_doc_texts=path_doc_texts,
                    path_entity_texts=path_entity_texts,
                )
            scores = score_tensor.detach().cpu()
            for row_index, (original_index, request) in enumerate(chunk):
                actions = list(request.get("candidate_actions") or [])
                results[original_index] = {
                    transition_action_key(
                        str(action.get("entity_id", "")),
                        str(action.get("next_doc_id", "")),
                    ): float(scores[row_index, action_index])
                    for action_index, action in enumerate(actions)
                }
        return results
