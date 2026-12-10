from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from brie_rag.policy.artifacts import load_embedding_bank


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 10) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        encoding = torch.zeros(max_len, d_model)
        encoding[:, 0::2] = torch.sin(position * div_term)
        encoding[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", encoding)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.pe[: values.size(1)]


class PrecomputedTextEncoder(nn.Module):
    def __init__(
        self,
        embedding_path: str | Path,
        device: str = "cpu",
        embedding_bank_device: str | None = None,
    ) -> None:
        super().__init__()
        bank = load_embedding_bank(embedding_path)
        self.text_to_index = {text: index for index, text in enumerate(bank)}
        matrix = np.stack(list(bank.values()), axis=0).astype(np.float32, copy=False)
        self._dim = int(matrix.shape[1])

        model_device = torch.device(device)
        bank_device = torch.device(embedding_bank_device or device)
        bank_tensor = torch.from_numpy(matrix).to(bank_device)
        self._embedding_bank_is_buffer = bank_device == model_device
        if self._embedding_bank_is_buffer:
            self.register_buffer("embedding_bank", bank_tensor, persistent=False)
        else:
            self.embedding_bank = bank_tensor
        self.register_buffer("zero_embedding", torch.zeros(1, self._dim))

    @property
    def hidden_size(self) -> int:
        return self._dim

    def forward(self, texts: Sequence[str]) -> torch.Tensor:
        missing = [str(text) for text in texts if str(text) not in self.text_to_index]
        if missing:
            examples = ", ".join(repr(text[:80]) for text in missing[:3])
            raise KeyError(
                f"{len(missing)} texts are missing from the NPZ embedding bank. Examples: {examples}"
            )
        if not texts:
            return self.zero_embedding.new_zeros((0, self._dim))

        bank = self.embedding_bank
        indices = torch.tensor(
            [self.text_to_index[str(text)] for text in texts],
            dtype=torch.long,
            device=bank.device,
        )
        output = bank.index_select(0, indices)
        if output.device != self.zero_embedding.device:
            output = output.to(self.zero_embedding.device)
        return output


class TransitionPolicyNetworkCore(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 512,
        action_doc_scale: float = 0.3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.action_doc_scale = float(action_doc_scale)
        self.entity_norm = nn.LayerNorm(hidden_dim)
        self.doc_norm = nn.LayerNorm(hidden_dim)
        self.action_projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim * 5, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        query_emb: torch.Tensor,
        current_doc_emb: torch.Tensor,
        path_emb: torch.Tensor,
        entity_embs: list[torch.Tensor],
        next_doc_embs: list[torch.Tensor],
    ) -> torch.Tensor:
        if len(entity_embs) != len(next_doc_embs):
            raise ValueError("entity and next-document rows must have equal lengths")
        counts = [row.size(0) for row in entity_embs]
        max_actions = max(counts, default=0)
        scores = torch.full(
            (len(entity_embs), max_actions),
            float("-inf"),
            device=query_emb.device,
            dtype=query_emb.dtype,
        )
        if not counts or sum(counts) == 0:
            return scores

        state_emb = query_emb + current_doc_emb
        flat_entities = torch.cat(entity_embs, dim=0)
        flat_next_docs = torch.cat(next_doc_embs, dim=0)
        row_indices = torch.repeat_interleave(
            torch.arange(len(entity_embs), device=query_emb.device),
            torch.tensor(counts, device=query_emb.device),
        )
        entity_part = self.entity_norm(flat_entities)
        doc_part = self.doc_norm(flat_next_docs)
        action_raw = torch.cat([entity_part, self.action_doc_scale * doc_part], dim=-1)
        action_emb = self.action_projection(action_raw)
        state_exp = state_emb.index_select(0, row_indices)
        path_exp = path_emb.index_select(0, row_indices)
        combined = torch.cat(
            [
                state_exp,
                action_emb,
                state_exp * action_emb,
                path_exp,
                path_exp * action_emb,
            ],
            dim=-1,
        )
        flat_scores = self.policy_head(combined).squeeze(-1)

        offset = 0
        for row_index, count in enumerate(counts):
            if count:
                scores[row_index, :count] = flat_scores[offset : offset + count]
                offset += count
        return scores


class PrecomputedTransitionPolicyNetwork(nn.Module):
    """Current pair-action policy backed by a safe precomputed embedding bank."""

    def __init__(
        self,
        embedding_path: str | Path,
        hidden_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1,
        action_doc_scale: float = 0.3,
        device: str = "cpu",
        embedding_bank_device: str | None = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.text_encoder = PrecomputedTextEncoder(
            embedding_path=embedding_path,
            device=device,
            embedding_bank_device=embedding_bank_device,
        )
        self.embedding_dim = self.text_encoder.hidden_size
        self.query_projection = nn.Sequential(
            nn.Linear(self.embedding_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        self.doc_projection = nn.Sequential(
            nn.Linear(self.embedding_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        self.entity_projection = nn.Sequential(
            nn.Linear(self.embedding_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        self.path_step_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        self.path_pos_encoding = PositionalEncoding(hidden_dim, max_len=10)
        self.path_attention = nn.MultiheadAttention(
            hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.path_aggregator = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        self.core = TransitionPolicyNetworkCore(
            hidden_dim=hidden_dim,
            action_doc_scale=action_doc_scale,
            dropout=dropout,
        )

    def encode_text(self, texts: Sequence[str], projection: nn.Module) -> torch.Tensor:
        with torch.no_grad():
            embeddings = self.text_encoder(texts)
        return projection(embeddings)

    def encode_path_history(
        self,
        path_doc_texts: list[list[str]],
        path_entity_texts: list[list[str]],
        query_emb: torch.Tensor,
    ) -> torch.Tensor:
        if len(path_doc_texts) != len(path_entity_texts):
            raise ValueError("path document and entity batches must have equal lengths")
        if any(len(docs) != len(entities) for docs, entities in zip(path_doc_texts, path_entity_texts)):
            raise ValueError("each path must contain paired document and entity history items")

        batch_size = len(path_doc_texts)
        max_len = max((len(items) for items in path_doc_texts), default=0)
        if max_len == 0:
            return torch.zeros(batch_size, self.hidden_dim, device=query_emb.device)

        all_doc_texts = [text for row in path_doc_texts for text in row]
        all_entity_texts = [text for row in path_entity_texts for text in row]
        doc_embs = self.encode_text(all_doc_texts, self.doc_projection)
        entity_embs = self.encode_text(all_entity_texts, self.entity_projection)
        steps: list[torch.Tensor] = []
        offset = 0
        for docs in path_doc_texts:
            length = len(docs)
            if length == 0:
                steps.append(torch.zeros(max_len, self.hidden_dim, device=query_emb.device))
                continue
            pair = torch.cat(
                [doc_embs[offset : offset + length], entity_embs[offset : offset + length]],
                dim=-1,
            )
            encoded = self.path_step_encoder(pair)
            offset += length
            if length < max_len:
                padding = torch.zeros(max_len - length, self.hidden_dim, device=query_emb.device)
                encoded = torch.cat([encoded, padding], dim=0)
            steps.append(encoded)

        # Kept checkpoint-compatible: the active model attends over zero padding without a mask.
        step_tensor = self.path_pos_encoding(torch.stack(steps, dim=0))
        attended, _ = self.path_attention(step_tensor, step_tensor, step_tensor)
        return self.path_aggregator(attended.mean(dim=1))

    def forward(
        self,
        query_texts: list[str],
        current_doc_texts: list[str],
        candidate_entity_texts: list[list[str]],
        candidate_next_doc_texts: list[list[str]],
        path_doc_texts: list[list[str]],
        path_entity_texts: list[list[str]],
    ) -> torch.Tensor:
        batch_size = len(query_texts)
        lengths = {
            len(current_doc_texts),
            len(candidate_entity_texts),
            len(candidate_next_doc_texts),
            len(path_doc_texts),
            len(path_entity_texts),
        }
        if lengths != {batch_size}:
            raise ValueError("all policy input batches must have equal lengths")
        if any(
            len(entities) != len(documents)
            for entities, documents in zip(candidate_entity_texts, candidate_next_doc_texts)
        ):
            raise ValueError("each candidate entity must have a paired next document")

        query_emb = self.encode_text(query_texts, self.query_projection)
        current_doc_emb = self.encode_text(current_doc_texts, self.doc_projection)
        path_emb = self.encode_path_history(path_doc_texts, path_entity_texts, query_emb)
        flat_entities = [text for row in candidate_entity_texts for text in row]
        flat_documents = [text for row in candidate_next_doc_texts for text in row]
        flat_entity_embs = self.encode_text(flat_entities, self.entity_projection)
        flat_document_embs = self.encode_text(flat_documents, self.doc_projection)

        entity_rows: list[torch.Tensor] = []
        document_rows: list[torch.Tensor] = []
        offset = 0
        for row in candidate_entity_texts:
            count = len(row)
            entity_rows.append(flat_entity_embs[offset : offset + count])
            document_rows.append(flat_document_embs[offset : offset + count])
            offset += count
        return self.core(query_emb, current_doc_emb, path_emb, entity_rows, document_rows)
