from __future__ import annotations

from typing import Iterable

import torch
import torch.nn.functional as F

from brie_rag.retrieval.policy_state import (
    doc_item_to_text,
    entity_item_to_text,
    example_path_doc_state_texts,
    example_path_entity_state_texts,
)
from brie_rag.training.transition_data import TransitionTrainingExample


class TransitionPolicyDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        examples: list[TransitionTrainingExample],
        action_doc_text_char_limit: int = 800,
    ) -> None:
        self.examples = examples
        self.action_doc_text_char_limit = int(action_doc_text_char_limit)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        example = self.examples[index]
        positive_set = set(example.positive_action_indices)
        labels = example.action_labels or [
            1.0 if action_index in positive_set else 0.0
            for action_index in range(len(example.candidate_actions))
        ]
        return {
            "query_text": example.question_text,
            "current_doc_text": doc_item_to_text(example.current_doc_item),
            "candidate_entity_texts": [
                entity_item_to_text(action.entity_item)
                for action in example.candidate_actions
            ],
            "candidate_next_doc_texts": [
                doc_item_to_text(action.next_doc_item)[: self.action_doc_text_char_limit]
                for action in example.candidate_actions
            ],
            "path_doc_texts": [
                text[: self.action_doc_text_char_limit]
                for text in example_path_doc_state_texts(example, max_history_len=5)
            ],
            "path_entity_texts": example_path_entity_state_texts(example, max_history_len=5),
            "positive_action_indices": list(example.positive_action_indices),
            "action_labels": list(labels),
        }


def collate_transition_batch(batch: list[dict]) -> dict:
    return {
        "query_texts": [item["query_text"] for item in batch],
        "current_doc_texts": [item["current_doc_text"] for item in batch],
        "candidate_entity_texts": [item["candidate_entity_texts"] for item in batch],
        "candidate_next_doc_texts": [item["candidate_next_doc_texts"] for item in batch],
        "path_doc_texts": [item["path_doc_texts"] for item in batch],
        "path_entity_texts": [item["path_entity_texts"] for item in batch],
        "positive_action_indices": [item["positive_action_indices"] for item in batch],
        "action_labels": [item["action_labels"] for item in batch],
    }


def _candidate_count(
    scores: torch.Tensor,
    row_index: int,
    candidate_counts: list[int] | None,
) -> int:
    count = scores.size(1) if candidate_counts is None else int(candidate_counts[row_index])
    if not 0 <= count <= scores.size(1):
        raise ValueError(f"candidate count out of range for row {row_index}: {count}")
    return count


def multi_positive_loss(
    scores: torch.Tensor,
    positive_indices: list[list[int]],
    candidate_counts: list[int] | None = None,
) -> torch.Tensor:
    if scores.ndim != 2 or len(positive_indices) != scores.size(0):
        raise ValueError("scores and positive-index rows must have matching batch dimensions")
    if candidate_counts is not None and len(candidate_counts) != scores.size(0):
        raise ValueError("candidate_counts must match the score batch size")

    losses: list[torch.Tensor] = []
    for row_index, positives in enumerate(positive_indices):
        count = _candidate_count(scores, row_index, candidate_counts)
        invalid = [index for index in positives if not 0 <= int(index) < count]
        if invalid:
            raise ValueError(f"positive action index out of range in row {row_index}: {invalid}")
        if not positives:
            continue
        row = scores[row_index, :count]
        index_tensor = torch.tensor(positives, dtype=torch.long, device=scores.device)
        positive_scores = row.index_select(0, index_tensor)
        losses.append(torch.logsumexp(row, dim=0) - torch.logsumexp(positive_scores, dim=0))
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def balanced_bce_loss(
    scores: torch.Tensor,
    action_labels: list[list[float]],
    candidate_counts: list[int] | None = None,
) -> torch.Tensor:
    if scores.ndim != 2 or len(action_labels) != scores.size(0):
        raise ValueError("scores and action-label rows must have matching batch dimensions")
    losses: list[torch.Tensor] = []
    for row_index, labels in enumerate(action_labels):
        count = _candidate_count(scores, row_index, candidate_counts)
        if len(labels) != count:
            raise ValueError(f"action labels must match candidate count in row {row_index}")
        if not labels:
            continue
        row_scores = scores[row_index, :count]
        targets = torch.tensor(labels, dtype=row_scores.dtype, device=scores.device)
        item_losses = F.binary_cross_entropy_with_logits(row_scores, targets, reduction="none")
        positive_mask = targets > 0.5
        negative_mask = ~positive_mask
        group_losses = []
        if bool(positive_mask.any()):
            group_losses.append(item_losses[positive_mask].mean())
        if bool(negative_mask.any()):
            group_losses.append(item_losses[negative_mask].mean())
        if group_losses:
            losses.append(torch.stack(group_losses).mean())
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def train_epoch(
    model: torch.nn.Module,
    batches: Iterable[dict],
    optimizer: torch.optim.Optimizer,
    bce_weight: float = 1.0,
    max_grad_norm: float = 1.0,
) -> dict[str, float | int]:
    model.train()
    total_loss = 0.0
    batch_count = 0
    updated_batches = 0
    processed_rows = 0
    skipped_rows = 0

    for batch in batches:
        scores = model(
            batch["query_texts"],
            batch["current_doc_texts"],
            batch["candidate_entity_texts"],
            batch["candidate_next_doc_texts"],
            batch["path_doc_texts"],
            batch["path_entity_texts"],
        )
        candidate_counts = [len(row) for row in batch["candidate_entity_texts"]]
        active_rows = [
            index
            for index, positives in enumerate(batch["positive_action_indices"])
            if positives
        ]
        processed_rows += len(active_rows)
        skipped_rows += scores.size(0) - len(active_rows)
        batch_count += 1
        if not active_rows:
            continue

        active_scores = scores[active_rows]
        active_positives = [batch["positive_action_indices"][index] for index in active_rows]
        active_labels = [batch["action_labels"][index] for index in active_rows]
        active_counts = [candidate_counts[index] for index in active_rows]
        loss = multi_positive_loss(active_scores, active_positives, active_counts)
        if float(bce_weight) != 0.0:
            loss = loss + float(bce_weight) * balanced_bce_loss(
                active_scores,
                active_labels,
                active_counts,
            )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(max_grad_norm))
        optimizer.step()
        total_loss += float(loss.detach().cpu())
        updated_batches += 1

    return {
        "loss": total_loss / float(max(updated_batches, 1)),
        "batches": batch_count,
        "updated_batches": updated_batches,
        "processed_rows": processed_rows,
        "skipped_rows": skipped_rows,
    }
