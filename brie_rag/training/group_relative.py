from __future__ import annotations

import random
import signal
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from brie_rag.evaluation.recall import resolve_gold_doc_ids
from brie_rag.retrieval.policy_state import (
    doc_item_to_text,
    document_state_text,
    entity_item_to_text,
    path_doc_state_texts,
    path_entity_state_texts,
)
from brie_rag.retrieval.policy_beam_search import _PathCandidate
from brie_rag.schemas import is_doc_node, is_entity_node


class RolloutTimeoutError(TimeoutError):
    """Raised when one retrieval rollout exceeds its configured deadline."""


def seed_everything(seed: int) -> None:
    value = int(seed)
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


@dataclass
class GroupRelativeConfig:
    learning_rate: float = 1e-5
    group_size: int = 4
    temperature: float = 1.0
    baseline_type: str = "mean"
    reward_mode: str = "rank_path_v1"
    target_k: int = 10
    reward_top_k: int = 10
    full_recall_weight: float = 0.5
    rank_weight: float = 0.5
    path_weight: float = 0.5
    min_reward_diff: float = 1e-4
    max_grad_norm: float = 1.0
    action_candidate_limit: int = 64
    action_doc_text_char_limit: int = 800
    sample_timeout_seconds: float = 0.0
    seed: int = 13
    adaptive_group_size: bool = True
    min_group_size: int = 2

    def __post_init__(self) -> None:
        if self.group_size < 2:
            raise ValueError("group_size must be at least 2")
        if self.min_group_size < 2:
            raise ValueError("min_group_size must be at least 2")
        if self.min_group_size > self.group_size:
            raise ValueError("min_group_size cannot exceed group_size")
        if self.temperature < 0.0:
            raise ValueError("temperature must be non-negative")
        if self.target_k <= 0 or self.reward_top_k <= 0:
            raise ValueError("target_k and reward_top_k must be positive")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")
        if self.action_candidate_limit < 2:
            raise ValueError("action_candidate_limit must be at least 2")
        if self.baseline_type not in {"mean", "greedy", "none"}:
            raise ValueError("baseline_type must be 'mean', 'greedy', or 'none'")

    def should_skip_group(self, rewards: Sequence[float]) -> bool:
        if len(rewards) < 2:
            return True
        return max(rewards) - min(rewards) < float(self.min_reward_diff)


@dataclass(frozen=True)
class RolloutReward:
    total: float
    support_recall: float
    full_recall: float
    rank_score: float
    path_coverage: float
    missing_gold_recovery: float


def reward_for_rollout(
    retrieved_doc_ids: Sequence[str],
    gold_doc_ids: Sequence[str],
    path_doc_ids: Sequence[str] | None = None,
    seed_doc_ids: Sequence[str] | None = None,
    mode: str = "rank_path_v1",
    top_k: int = 10,
    full_recall_weight: float = 0.5,
    rank_weight: float = 0.5,
    path_weight: float = 0.5,
) -> RolloutReward:
    gold = list(dict.fromkeys(str(item) for item in gold_doc_ids if str(item)))
    if not gold:
        return RolloutReward(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    selected = [str(item) for item in retrieved_doc_ids[: max(1, int(top_k))] if str(item)]
    selected_set = set(selected)
    gold_set = set(gold)
    support_recall = len(gold_set & selected_set) / float(len(gold_set))
    full_recall = 1.0 if gold_set.issubset(selected_set) else 0.0
    rank_score = sum(
        1.0 / float(selected.index(doc_id) + 1)
        for doc_id in gold
        if doc_id in selected_set
    ) / float(len(gold))
    path_set = {str(item) for item in (path_doc_ids or []) if str(item)}
    path_coverage = len(gold_set & path_set) / float(len(gold_set))
    seed_set = {
        str(item)
        for item in (seed_doc_ids or [])[: max(1, int(top_k))]
        if str(item)
    }
    missing_gold = gold_set - seed_set if seed_set else set(gold_set)
    missing_gold_recovery = len(missing_gold & selected_set) / float(max(1, len(missing_gold)))

    normalized_mode = str(mode or "rank_path_v1")
    if normalized_mode in {"support_completion_v1", "support_completion"}:
        total = support_recall + float(full_recall_weight) * full_recall
    elif normalized_mode in {"support_completion_rank_path_v1", "support_rank_path"}:
        total = (
            support_recall
            + float(full_recall_weight) * full_recall
            + float(rank_weight) * rank_score
            + float(path_weight) * path_coverage
        )
    elif normalized_mode in {"rank_path_v1", "rank_path"}:
        total = float(rank_weight) * rank_score + float(path_weight) * path_coverage
    elif normalized_mode in {"full_support_rank_v1", "full_support_rank"}:
        total = full_recall + float(rank_weight) * rank_score
    elif normalized_mode in {"missing_gold_recovery_v1", "missing_gold_recovery"}:
        total = missing_gold_recovery + float(full_recall_weight) * full_recall
    elif normalized_mode in {"rank_v1", "rank"}:
        total = rank_score
    elif normalized_mode in {"path_v1", "path"}:
        total = path_coverage
    else:
        raise ValueError(f"Unsupported group-relative reward mode: {mode}")
    return RolloutReward(
        total=float(total),
        support_recall=float(support_recall),
        full_recall=float(full_recall),
        rank_score=float(rank_score),
        path_coverage=float(path_coverage),
        missing_gold_recovery=float(missing_gold_recovery),
    )


def relative_advantages(
    rewards: Iterable[float],
    baseline_type: str = "mean",
) -> list[float]:
    values = [float(value) for value in rewards]
    if not values:
        return []
    if baseline_type == "mean":
        baseline = sum(values) / float(len(values))
    elif baseline_type == "greedy":
        baseline = max(values)
    elif baseline_type == "none":
        baseline = 0.0
    else:
        raise ValueError(f"Unsupported baseline type: {baseline_type}")
    return [value - baseline for value in values]


def group_relative_action_loss(
    scores: torch.Tensor,
    chosen_indices: Sequence[int] | torch.Tensor,
    advantages: Sequence[float] | torch.Tensor,
    candidate_counts: Sequence[int] | None = None,
) -> torch.Tensor:
    if scores.ndim != 2:
        raise ValueError("scores must be a two-dimensional tensor")
    chosen = torch.as_tensor(chosen_indices, dtype=torch.long, device=scores.device)
    advantage_tensor = torch.as_tensor(advantages, dtype=scores.dtype, device=scores.device)
    if chosen.numel() != scores.size(0) or advantage_tensor.numel() != scores.size(0):
        raise ValueError("chosen indices and advantages must match the score batch size")
    if candidate_counts is not None and len(candidate_counts) != scores.size(0):
        raise ValueError("candidate_counts must match the score batch size")

    losses: list[torch.Tensor] = []
    for row_index in range(scores.size(0)):
        count = scores.size(1) if candidate_counts is None else int(candidate_counts[row_index])
        chosen_index = int(chosen[row_index])
        if not 1 <= count <= scores.size(1):
            raise ValueError(f"candidate count out of range in row {row_index}: {count}")
        if not 0 <= chosen_index < count:
            raise ValueError(f"chosen action index out of range in row {row_index}: {chosen_index}")
        log_probability = F.log_softmax(scores[row_index, :count], dim=-1)[chosen_index]
        losses.append(-advantage_tensor[row_index] * log_probability)
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


@dataclass
class PairActionDecision:
    query_text: str
    current_doc_text: str
    candidate_entity_texts: list[str]
    candidate_next_doc_texts: list[str]
    path_doc_texts: list[str]
    path_entity_texts: list[str]
    chosen_index: int


@dataclass
class RetrievalRollout:
    retrieved_doc_ids: list[str]
    path_doc_ids: list[str]
    seed_doc_ids: list[str]
    decisions: list[PairActionDecision] = field(default_factory=list)
    reward: RolloutReward | None = None


@dataclass
class GroupUpdateResult:
    updated: bool
    loss: float = 0.0
    grad_norm: float = 0.0
    rows: int = 0
    skipped_reason: str = ""
    rewards: list[float] = field(default_factory=list)
    advantages: list[float] = field(default_factory=list)


class GroupRelativePolicyTrainer:
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        config: GroupRelativeConfig | None = None,
        pipeline: Any | None = None,
        checkpoint_callback: Callable[[dict[str, Any]], None] | None = None,
        checkpoint_config: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.config = config or GroupRelativeConfig()
        self.optimizer = optimizer or torch.optim.AdamW(
            model.parameters(), lr=self.config.learning_rate
        )
        self.pipeline = pipeline
        self.checkpoint_callback = checkpoint_callback
        self.checkpoint_config = dict(checkpoint_config or {})
        self.global_step = 0

    def update_from_scores(
        self,
        scores: torch.Tensor,
        chosen_indices: Sequence[int],
        advantages: Sequence[float],
        candidate_counts: Sequence[int] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> GroupUpdateResult:
        advantage_values = [float(value) for value in advantages]
        if not advantage_values or max(abs(value) for value in advantage_values) < 1e-12:
            return GroupUpdateResult(
                updated=False,
                rows=len(advantage_values),
                skipped_reason="zero_advantages",
                advantages=advantage_values,
            )

        loss = group_relative_action_loss(
            scores,
            chosen_indices,
            advantage_values,
            candidate_counts=candidate_counts,
        )
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.max_grad_norm
        )
        self.optimizer.step()
        self.global_step += 1
        result = GroupUpdateResult(
            updated=True,
            loss=float(loss.detach().cpu()),
            grad_norm=float(grad_norm_tensor.detach().cpu()),
            rows=len(advantage_values),
            advantages=advantage_values,
        )
        if self.checkpoint_callback is not None:
            self.checkpoint_callback(
                {
                    **dict(metadata or {}),
                    "global_step": self.global_step,
                    "loss": result.loss,
                    "grad_norm": result.grad_norm,
                    "rows": result.rows,
                }
            )
        return result

    def update_from_group_scores(
        self,
        scores: torch.Tensor,
        chosen_indices: Sequence[int],
        rewards: Sequence[float],
        candidate_counts: Sequence[int] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> GroupUpdateResult:
        reward_values = [float(value) for value in rewards]
        if self.config.should_skip_group(reward_values):
            return GroupUpdateResult(
                updated=False,
                rows=len(reward_values),
                skipped_reason="zero_reward_spread",
                rewards=reward_values,
                advantages=relative_advantages(reward_values, self.config.baseline_type),
            )
        advantages = relative_advantages(reward_values, self.config.baseline_type)
        result = self.update_from_scores(
            scores=scores,
            chosen_indices=chosen_indices,
            advantages=advantages,
            candidate_counts=candidate_counts,
            metadata=metadata,
        )
        result.rewards = reward_values
        return result

    def run_with_timeout(self, function: Callable[[], Any]) -> Any:
        timeout = float(self.config.sample_timeout_seconds)
        if timeout <= 0.0:
            return function()
        if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "SIGALRM"):
            started = time.monotonic()
            result = function()
            if time.monotonic() - started > timeout:
                raise RolloutTimeoutError(f"rollout exceeded {timeout:.3f}s")
            return result

        def raise_timeout(signum, frame):
            raise RolloutTimeoutError(f"rollout exceeded {timeout:.3f}s")

        old_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, raise_timeout)
        old_timer = signal.setitimer(signal.ITIMER_REAL, timeout)
        try:
            return function()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, old_handler)
            if old_timer[0] > 0.0:
                signal.setitimer(signal.ITIMER_REAL, old_timer[0], old_timer[1])

    def _decision_from_path_step(
        self,
        retriever: Any,
        path: Any,
        offset: int,
        subgraph: Any,
        store: Any,
    ) -> PairActionDecision | None:
        nodes = list(path.node_ids)
        current_node, entity_node, next_doc_node = nodes[offset : offset + 3]
        if not (
            is_doc_node(current_node)
            and is_entity_node(entity_node)
            and is_doc_node(next_doc_node)
        ):
            return None
        prefix = nodes[: offset + 1]
        candidate = _PathCandidate(
            node_ids=prefix,
            doc_ids=[store.unwrap_node_id(node) for node in prefix if is_doc_node(node)],
            entity_ids=[store.unwrap_node_id(node) for node in prefix if is_entity_node(node)],
            score=0.0,
        )
        current_doc_id = store.unwrap_node_id(current_node)
        chosen_pair = (
            store.unwrap_node_id(entity_node),
            store.unwrap_node_id(next_doc_node),
        )
        actions = retriever._transition_actions_for_doc(
            current_doc_id=current_doc_id,
            candidate=candidate,
            subgraph=subgraph,
            store=store,
        )
        chosen_action = next(
            (
                action
                for action in actions
                if (
                    str(action.get("entity_id", "")),
                    str(action.get("next_doc_id", "")),
                )
                == chosen_pair
            ),
            None,
        )
        if chosen_action is None:
            return None
        limited_actions = list(actions[: self.config.action_candidate_limit])
        if chosen_action not in limited_actions:
            limited_actions[-1] = chosen_action
        if len(limited_actions) < 2:
            return None
        chosen_index = limited_actions.index(chosen_action)
        history = retriever._policy_path_history(candidate, store)
        return PairActionDecision(
            query_text=str(subgraph.query.text),
            current_doc_text=document_state_text(current_doc_id, store),
            candidate_entity_texts=[
                entity_item_to_text(action.get("entity_item"))
                if action.get("entity_item")
                else str(action.get("entity_id", ""))
                for action in limited_actions
            ],
            candidate_next_doc_texts=[
                (
                    doc_item_to_text(action.get("next_doc_item"))
                    if action.get("next_doc_item")
                    else document_state_text(str(action.get("next_doc_id", "")), store)
                )[: self.config.action_doc_text_char_limit]
                for action in limited_actions
            ],
            path_doc_texts=[
                text[: self.config.action_doc_text_char_limit]
                for text in path_doc_state_texts(history, store)
            ],
            path_entity_texts=path_entity_state_texts(history, store),
            chosen_index=chosen_index,
        )

    def _decisions_from_paths(
        self,
        retriever: Any,
        paths: Sequence[Any],
        subgraph: Any,
        store: Any,
    ) -> list[PairActionDecision]:
        decisions: list[PairActionDecision] = []
        seen: set[tuple[Any, ...]] = set()
        for path in paths:
            nodes = list(path.node_ids)
            for offset in range(0, len(nodes) - 2, 2):
                decision = self._decision_from_path_step(
                    retriever,
                    path,
                    offset,
                    subgraph,
                    store,
                )
                if decision is None:
                    continue
                key = (
                    decision.current_doc_text,
                    tuple(decision.path_doc_texts),
                    tuple(decision.candidate_entity_texts),
                    tuple(decision.candidate_next_doc_texts),
                    decision.chosen_index,
                )
                if key in seen:
                    continue
                seen.add(key)
                decisions.append(decision)
        return decisions

    def _sample_rollout(self, subgraph: Any, store: Any) -> RetrievalRollout:
        if self.pipeline is None:
            raise RuntimeError("A pipeline is required for retrieval rollouts")
        retriever = self.pipeline.retriever
        if not hasattr(retriever, "_transition_actions_for_doc"):
            raise RuntimeError("Group-relative training requires pair-action policy beam retrieval")
        original_temperature = getattr(retriever, "temperature", 0.0)
        retriever.temperature = self.config.temperature
        try:
            paths = retriever.retrieve(subgraph, store)
        finally:
            retriever.temperature = original_temperature

        ranked = self.pipeline.doc_ranker.rank(
            seed_scores=subgraph.seed_scores,
            paths=paths,
            store=store,
            subgraph=subgraph,
            top_k=self.config.reward_top_k,
        )
        path_doc_ids = list(
            dict.fromkeys(doc_id for path in paths for doc_id in path.doc_ids if str(doc_id))
        )
        decisions = self._decisions_from_paths(retriever, paths, subgraph, store)
        return RetrievalRollout(
            retrieved_doc_ids=[item.doc_id for item in ranked[: self.config.reward_top_k]],
            path_doc_ids=path_doc_ids,
            seed_doc_ids=list(subgraph.seed_doc_ids),
            decisions=decisions,
        )

    def _scores_for_rollouts(
        self,
        rollouts: Sequence[RetrievalRollout],
        advantages: Sequence[float],
    ) -> tuple[torch.Tensor, list[int], list[float], list[int]] | None:
        decisions: list[PairActionDecision] = []
        action_advantages: list[float] = []
        for rollout, advantage in zip(rollouts, advantages):
            if abs(float(advantage)) < 1e-12:
                continue
            decisions.extend(rollout.decisions)
            action_advantages.extend([float(advantage)] * len(rollout.decisions))
        if not decisions:
            return None
        self.model.train()
        scores = self.model(
            [item.query_text for item in decisions],
            [item.current_doc_text for item in decisions],
            [item.candidate_entity_texts for item in decisions],
            [item.candidate_next_doc_texts for item in decisions],
            [item.path_doc_texts for item in decisions],
            [item.path_entity_texts for item in decisions],
        )
        return (
            scores,
            [item.chosen_index for item in decisions],
            action_advantages,
            [len(item.candidate_entity_texts) for item in decisions],
        )

    def train_question(
        self,
        question: dict[str, Any],
        dataset_name: str = "",
    ) -> GroupUpdateResult:
        if self.pipeline is None or self.pipeline.graph_store is None:
            raise RuntimeError("Load a graph into the training pipeline before rollouts")
        store = self.pipeline.graph_store
        gold_doc_ids = [
            str(doc_id)
            for doc_id in (question.get("gold_doc_ids") or resolve_gold_doc_ids(question, store))
            if str(doc_id)
        ]
        if not gold_doc_ids:
            return GroupUpdateResult(updated=False, skipped_reason="missing_gold")
        question_id = str(question.get("id", "question"))
        question_text = str(question.get("question", ""))
        subgraph = self.pipeline.build_query_subgraph(
            f"{dataset_name}-{question_id}", question_text
        )

        rollouts: list[RetrievalRollout] = []
        timeout_count = 0
        attempt_count = 0

        def sample_until(target_count: int) -> None:
            nonlocal attempt_count, timeout_count
            while len(rollouts) < target_count and attempt_count < self.config.group_size:
                attempt_count += 1
                try:
                    rollout = self.run_with_timeout(lambda: self._sample_rollout(subgraph, store))
                except RolloutTimeoutError:
                    timeout_count += 1
                    continue
                rollout.reward = reward_for_rollout(
                    retrieved_doc_ids=rollout.retrieved_doc_ids,
                    gold_doc_ids=gold_doc_ids,
                    path_doc_ids=rollout.path_doc_ids,
                    seed_doc_ids=rollout.seed_doc_ids,
                    mode=self.config.reward_mode,
                    top_k=self.config.target_k,
                    full_recall_weight=self.config.full_recall_weight,
                    rank_weight=self.config.rank_weight,
                    path_weight=self.config.path_weight,
                )
                rollouts.append(rollout)

        initial_group_size = (
            self.config.min_group_size
            if self.config.adaptive_group_size
            else self.config.group_size
        )
        sample_until(initial_group_size)
        if len(rollouts) >= 2 and self.config.adaptive_group_size:
            initial_rewards = [
                rollout.reward.total
                for rollout in rollouts
                if rollout.reward is not None
            ]
            if not self.config.should_skip_group(initial_rewards):
                sample_until(self.config.group_size)
        if len(rollouts) < 2:
            return GroupUpdateResult(
                updated=False,
                skipped_reason="insufficient_rollouts" if not timeout_count else "rollout_timeout",
            )

        rewards = [rollout.reward.total for rollout in rollouts if rollout.reward is not None]
        if self.config.should_skip_group(rewards):
            return GroupUpdateResult(
                updated=False,
                skipped_reason="zero_reward_spread",
                rewards=rewards,
                advantages=relative_advantages(rewards, self.config.baseline_type),
            )
        advantages = relative_advantages(rewards, self.config.baseline_type)
        policy_batch = self._scores_for_rollouts(rollouts, advantages)
        if policy_batch is None:
            return GroupUpdateResult(
                updated=False,
                skipped_reason="no_pair_actions",
                rewards=rewards,
                advantages=advantages,
            )
        scores, chosen_indices, action_advantages, candidate_counts = policy_batch
        result = self.update_from_scores(
            scores=scores,
            chosen_indices=chosen_indices,
            advantages=action_advantages,
            candidate_counts=candidate_counts,
            metadata={
                "question_id": question_id,
                "dataset": dataset_name,
                "rewards": rewards,
                "group_advantages": advantages,
                "timeouts": timeout_count,
            },
        )
        result.rewards = rewards
        result.advantages = advantages
        return result

    def save_checkpoint(
        self,
        path: str | Path,
        metadata: dict[str, Any] | None = None,
        checkpoint_config: dict[str, Any] | None = None,
    ) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        config = dict(self.checkpoint_config)
        config.update(checkpoint_config or {})
        payload = {
            "format_version": 1,
            "model_state_dict": self.model.state_dict(),
            "config": config,
            "training_metadata": {
                "objective": "group_relative_policy_gradient",
                "loss": "-advantage * log_probability",
                "global_step": self.global_step,
                "group_relative_config": asdict(self.config),
                **dict(metadata or {}),
            },
        }
        torch.save(payload, target)


GroupRelativeTrainer = GroupRelativePolicyTrainer
