"""
Enhanced beam search with optional policy-based scoring.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from brie_rag.config import RetrievalConfig
from brie_rag.retrieval.policy_state import (
    document_state_item,
    document_state_text,
    entity_state_item,
    path_doc_state_items,
    path_doc_state_texts,
    path_entity_state_items,
)
from brie_rag.retrieval.scorer import HeuristicPathScorer
from brie_rag.schemas import DocumentGraphStore, QuerySubgraph, RetrievedPath, doc_node_id, entity_node_id, is_doc_node, is_entity_node


def _transition_action_key(entity_id: str, next_doc_id: str) -> str:
    return f"{entity_id}\t{next_doc_id}"


@dataclass
class _PathCandidate:
    node_ids: List[str]
    doc_ids: List[str]
    entity_ids: List[str]
    score: float
    transition_scores: List[float] = field(default_factory=list)

    @property
    def entity_id_set(self) -> set[str]:
        return set(self.entity_ids)


@dataclass
class TransitionBeamStateTrace:
    question_text: str
    current_doc_id: str
    node_ids: List[str]
    doc_ids: List[str]
    entity_ids: List[str]
    path_history: List[Tuple[str, str]]
    actions: List[dict]
    action_scores: Dict[str, float]


class PolicyBeamPathRetriever:
    """
    Enhanced beam path retriever with optional policy-based scoring.

    Can use either:
    1. Heuristic scoring (default)
    2. Policy network scoring (if policy_scorer provided)
    3. Hybrid scoring (blend of both)
    """

    def __init__(
        self,
        config: RetrievalConfig,
        scorer: HeuristicPathScorer | None = None,
        policy_scorer=None,  # PolicyScorer from policy_scorer.py
        policy_weight: float = 0.7,
        temperature: float = 0.0,  # Temperature for sampling (0 = deterministic)
    ):
        self.config = config
        self.scorer = scorer or HeuristicPathScorer(config)
        self.policy_scorer = policy_scorer
        self.policy_weight = policy_weight
        self.use_policy = policy_scorer is not None
        self.temperature = temperature  # For GRPO sampling

    def _apply_temperature_sampling(
        self,
        neighbors: List[str],
        scores: Dict[str, float],
        temperature: float,
    ) -> List[str]:
        """
        Apply temperature-based sampling to neighbor selection.

        Uses softmax probability sampling for true randomness.

        Args:
            neighbors: List of neighbor node IDs
            scores: Dict mapping node ID to score
            temperature: Sampling temperature (0 = deterministic, >0 = stochastic)

        Returns:
            Reordered list of neighbors with temperature-based randomness
        """
        if temperature <= 0.0 or len(neighbors) <= 1:
            # Deterministic: return sorted by score
            return sorted(neighbors, key=lambda n: scores.get(n, 0.0), reverse=True)

        import numpy as np

        # Get scores as array
        neighbor_scores = np.array([scores.get(n, 0.0) for n in neighbors])

        # Normalize scores to avoid overflow
        neighbor_scores = neighbor_scores - neighbor_scores.max()

        # Compute softmax probabilities with temperature
        exp_scores = np.exp(neighbor_scores / temperature)
        probs = exp_scores / exp_scores.sum()

        # Handle numerical issues: ensure probabilities sum to 1 and are non-negative
        probs = np.maximum(probs, 0.0)
        probs = probs / probs.sum()

        # Check if we have enough non-zero probabilities
        non_zero_count = np.count_nonzero(probs)
        if non_zero_count < len(neighbors):
            # Not enough non-zero probabilities for sampling without replacement
            # Fall back to deterministic sorting
            return sorted(neighbors, key=lambda n: scores.get(n, 0.0), reverse=True)

        try:
            # Sample without replacement according to probabilities
            sampled_indices = np.random.choice(
                len(neighbors),
                size=len(neighbors),
                replace=False,
                p=probs
            )
            return [neighbors[i] for i in sampled_indices]
        except ValueError:
            # If sampling still fails, fall back to deterministic
            return sorted(neighbors, key=lambda n: scores.get(n, 0.0), reverse=True)

    def _compute_heuristic_entity_score(
        self,
        entity_id: str,
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
    ) -> float:
        """Compute heuristic score for entity"""
        entity_df = len(store.entity_to_doc_ids.get(entity_id, []))
        token_count = len(entity_id.split())
        phrase_bonus = 0.35 if token_count >= 2 else 0.0
        rare_bonus = 0.5 if 1 < entity_df <= 4 else 0.0
        query_bonus = 0.15 * float(subgraph.entity_seed_scores.get(entity_id, 0.0))
        return phrase_bonus + rare_bonus + query_bonus

    def _candidate_neighbors(
        self,
        node_id: str,
        candidate: _PathCandidate,
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
    ) -> List[str]:
        if node_id not in subgraph.graph:
            return []
        return [
            neighbor
            for neighbor in subgraph.graph.neighbors(node_id)
            if neighbor not in candidate.node_ids and store.node_type(neighbor) != store.node_type(node_id)
        ]

    @staticmethod
    def _path_history(candidate: _PathCandidate, store: DocumentGraphStore) -> List[Tuple[str, str]]:
        path_history: List[Tuple[str, str]] = []
        for i in range(0, len(candidate.node_ids) - 1, 2):
            if i + 1 < len(candidate.node_ids):
                doc_node = candidate.node_ids[i]
                entity_node = candidate.node_ids[i + 1]
                if is_doc_node(doc_node) and is_entity_node(entity_node):
                    path_history.append((
                        store.unwrap_node_id(doc_node),
                        store.unwrap_node_id(entity_node),
                    ))
        return path_history

    def _policy_path_history(
        self,
        candidate: _PathCandidate,
        store: DocumentGraphStore,
    ) -> List[Tuple[str, str]]:
        history_mode = str(getattr(self.config, "policy_history_mode", "normal") or "normal")
        if not bool(getattr(self.config, "policy_use_history", True)) or history_mode == "none":
            return []
        path_history = self._path_history(candidate, store)
        if history_mode != "shuffle" or len(path_history) <= 1:
            return path_history
        seed_material = "|".join(
            [
                str(getattr(self.config, "policy_history_shuffle_seed", 13)),
                *candidate.node_ids,
            ]
        )
        seed = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:16], 16)
        shuffled = list(path_history)
        random.Random(seed).shuffle(shuffled)
        return shuffled

    def _rank_neighbors_with_policy_scores(
        self,
        node_id: str,
        neighbors: List[str],
        entity_neighbors: List[str],
        doc_neighbors: List[str],
        entity_ids: List[str],
        policy_scores: Dict[str, float],
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
    ) -> List[str]:
        entity_scores: Dict[str, float] = {}
        for entity_id, entity_node in zip(entity_ids, entity_neighbors):
            policy_score = float(policy_scores.get(entity_id, 0.0))
            if self.policy_weight >= 1.0:
                score = policy_score
            else:
                heuristic_score = self._compute_heuristic_entity_score(
                    entity_id=entity_id,
                    subgraph=subgraph,
                    store=store,
                )
                score = self.policy_weight * policy_score + (1.0 - self.policy_weight) * heuristic_score
            entity_scores[entity_node] = score

        for doc_node in doc_neighbors:
            doc_id = store.unwrap_node_id(doc_node)
            edge_weight = float(store.graph[node_id][doc_node].get("weight", 0.0))
            entity_scores[doc_node] = edge_weight + 0.55 * float(subgraph.seed_scores.get(doc_id, 0.0))

        if self.temperature > 0.0:
            ordered = self._apply_temperature_sampling(
                neighbors=neighbors,
                scores=entity_scores,
                temperature=self.temperature,
            )
        else:
            ordered = sorted(neighbors, key=lambda n: entity_scores.get(n, 0.0), reverse=True)
        return ordered[: self.config.max_branching_factor]

    def _top_neighbors(
        self,
        node_id: str,
        candidate: _PathCandidate,
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
    ) -> List[str]:
        neighbors = self._candidate_neighbors(node_id, candidate, subgraph, store)

        if not neighbors:
            return []

        # If using policy and current node is a document, use policy to score entity neighbors
        if self.use_policy and is_doc_node(node_id):
            entity_neighbors = [n for n in neighbors if is_entity_node(n)]
            doc_neighbors = [n for n in neighbors if is_doc_node(n)]

            if entity_neighbors:
                # Use policy to score entities
                current_doc_id = store.unwrap_node_id(node_id)
                entity_ids = [store.unwrap_node_id(n) for n in entity_neighbors]

                path_history = self._policy_path_history(candidate, store)

                # Score the full candidate set once. Calling the policy once per
                # entity repeats the same batched forward pass and makes dense
                # CQA-style candidate sets prohibitively slow.
                policy_scores = self.policy_scorer.score_entities(
                    query_text=subgraph.query.text,
                    current_doc_id=current_doc_id,
                    candidate_entities=entity_ids,
                    path_history=path_history,
                    current_doc_text=document_state_text(current_doc_id, store),
                    path_doc_texts=path_doc_state_texts(path_history, store),
                    current_doc_item=document_state_item(current_doc_id, store),
                    candidate_entity_items=[
                        entity_state_item(entity_id, store)
                        for entity_id in entity_ids
                    ],
                    path_doc_items=path_doc_state_items(path_history, store),
                    path_entity_items=path_entity_state_items(path_history, store),
                )
                return self._rank_neighbors_with_policy_scores(
                    node_id=node_id,
                    neighbors=neighbors,
                    entity_neighbors=entity_neighbors,
                    doc_neighbors=doc_neighbors,
                    entity_ids=entity_ids,
                    policy_scores=policy_scores,
                    subgraph=subgraph,
                    store=store,
                )

        # Fallback to heuristic scoring
        def neighbor_priority(neighbor: str) -> float:
            edge_weight = float(store.graph[node_id][neighbor].get("weight", 0.0))
            if is_doc_node(neighbor):
                doc_id = store.unwrap_node_id(neighbor)
                return edge_weight + 0.55 * float(subgraph.seed_scores.get(doc_id, 0.0))

            entity_id = store.unwrap_node_id(neighbor)
            entity_df = len(store.entity_to_doc_ids.get(entity_id, []))
            token_count = len(entity_id.split())
            phrase_bonus = 0.35 if token_count >= 2 else 0.0
            rare_bonus = 0.5 if 1 < entity_df <= 4 else 0.0
            query_bonus = 0.15 * float(subgraph.entity_seed_scores.get(entity_id, 0.0))
            novelty_bonus = (
                self.config.novelty_bonus
                if entity_id not in candidate.entity_id_set
                else 0.0
            )
            return edge_weight + query_bonus + phrase_bonus + rare_bonus + novelty_bonus

        # Apply temperature sampling if enabled
        if self.temperature > 0.0:
            neighbor_scores = {n: neighbor_priority(n) for n in neighbors}
            neighbors = self._apply_temperature_sampling(
                neighbors=neighbors,
                scores=neighbor_scores,
                temperature=self.temperature,
            )
        else:
            neighbors.sort(key=neighbor_priority, reverse=True)

        return neighbors[: self.config.max_branching_factor]

    def _append_expansions(
        self,
        proposed: List[_PathCandidate],
        candidate: _PathCandidate,
        neighbors: List[str],
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
    ) -> None:
        last_node_id = candidate.node_ids[-1]
        if not neighbors or is_doc_node(last_node_id):
            proposed.append(candidate)

        for neighbor in neighbors:
            transition_score, bridge_entities = self.scorer.score_transition(
                path_node_ids=candidate.node_ids,
                candidate_node_id=neighbor,
                subgraph=subgraph,
                store=store,
                used_entity_ids=candidate.entity_id_set,
            )
            _ = bridge_entities
            next_doc_ids = list(candidate.doc_ids)
            next_entity_ids = list(candidate.entity_ids)
            if is_doc_node(neighbor):
                next_doc_ids.append(store.unwrap_node_id(neighbor))
            else:
                next_entity_ids.append(store.unwrap_node_id(neighbor))
            proposed.append(
                _PathCandidate(
                    node_ids=[*candidate.node_ids, neighbor],
                    doc_ids=next_doc_ids,
                    entity_ids=next_entity_ids,
                    score=candidate.score + transition_score,
                    transition_scores=[*candidate.transition_scores, transition_score],
                )
            )

    def _transition_actions_for_doc(
        self,
        current_doc_id: str,
        candidate: _PathCandidate,
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
    ) -> List[dict]:
        current_node = doc_node_id(current_doc_id)
        if current_node not in subgraph.graph:
            return []

        actions: List[dict] = []
        seen: set[tuple[str, str]] = set()
        max_docs_per_entity = max(1, int(getattr(self.config, "max_docs_per_entity_action", 5)))
        max_actions = max(1, int(getattr(self.config, "max_pair_actions_per_state", 64)))
        for entity_node in subgraph.graph.neighbors(current_node):
            if not is_entity_node(entity_node) or entity_node in candidate.node_ids:
                continue
            entity_id = store.unwrap_node_id(entity_node)
            linked_doc_ids: list[str] = []
            for doc_node in subgraph.graph.neighbors(entity_node):
                if not is_doc_node(doc_node) or doc_node in candidate.node_ids:
                    continue
                doc_id = store.unwrap_node_id(doc_node)
                if doc_id == current_doc_id or doc_id not in store.documents:
                    continue
                linked_doc_ids.append(doc_id)
            linked_doc_ids.sort(
                key=lambda doc_id: (
                    float(subgraph.seed_scores.get(doc_id, 0.0)),
                    float(store.graph[entity_node][doc_node_id(doc_id)].get("weight", 0.0))
                    if store.graph.has_edge(entity_node, doc_node_id(doc_id))
                    else 0.0,
                ),
                reverse=True,
            )
            for next_doc_id in linked_doc_ids[:max_docs_per_entity]:
                key = (entity_id, next_doc_id)
                if key in seen:
                    continue
                seen.add(key)
                actions.append(
                    {
                        "entity_id": entity_id,
                        "next_doc_id": next_doc_id,
                        "entity_item": entity_state_item(entity_id, store),
                        "next_doc_item": document_state_item(next_doc_id, store),
                    }
                )
                if len(actions) >= max_actions:
                    return actions
        return actions

    def _append_transition_action_expansions(
        self,
        proposed: List[_PathCandidate],
        candidate: _PathCandidate,
        actions: List[dict],
        action_scores: Dict[str, float],
    ) -> None:
        if not actions:
            proposed.append(candidate)
            return

        action_by_key = {
            _transition_action_key(str(action["entity_id"]), str(action["next_doc_id"])): action
            for action in actions
        }
        if self.temperature > 0.0:
            ordered_keys = self._apply_temperature_sampling(
                neighbors=list(action_by_key.keys()),
                scores={
                    key: float(action_scores.get(key, 0.0))
                    for key in action_by_key
                },
                temperature=self.temperature,
            )
            ordered_actions = [action_by_key[key] for key in ordered_keys if key in action_by_key]
        else:
            ordered_actions = sorted(
                actions,
                key=lambda action: action_scores.get(
                    _transition_action_key(str(action["entity_id"]), str(action["next_doc_id"])),
                    0.0,
                ),
                reverse=True,
            )
        ordered_actions = ordered_actions[: self.config.max_branching_factor]
        for action in ordered_actions:
            entity_id = str(action["entity_id"])
            next_doc_id = str(action["next_doc_id"])
            score = float(action_scores.get(_transition_action_key(entity_id, next_doc_id), 0.0))
            proposed.append(
                _PathCandidate(
                    node_ids=[*candidate.node_ids, entity_node_id(entity_id), doc_node_id(next_doc_id)],
                    doc_ids=[*candidate.doc_ids, next_doc_id],
                    entity_ids=[*candidate.entity_ids, entity_id],
                    score=candidate.score + score,
                    transition_scores=[*candidate.transition_scores, score],
                )
            )

    def _coverage_state_doc_ids(
        self,
        candidate: _PathCandidate,
        subgraph: QuerySubgraph,
    ) -> set[str]:
        mode = str(getattr(self.config, "policy_coverage_state_mode", "full_state") or "full_state")
        if mode == "no_state":
            return set()
        if mode == "stale_state":
            return {str(doc_id) for doc_id in candidate.doc_ids[:1] if str(doc_id)}
        if mode == "random_state":
            pool = sorted({str(doc_id) for doc_id in subgraph.candidate_doc_ids if str(doc_id)})
            if not pool:
                return set()
            seed_material = "|".join([
                str(getattr(self.config, "policy_coverage_random_seed", 13)),
                *candidate.doc_ids,
            ])
            seed = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:16], 16)
            count = min(len(candidate.doc_ids), len(pool))
            return set(random.Random(seed).sample(pool, count))
        return {str(doc_id) for doc_id in candidate.doc_ids if str(doc_id)}

    def _coverage_state_entity_ids(
        self,
        candidate: _PathCandidate,
        subgraph: QuerySubgraph,
    ) -> set[str]:
        mode = str(getattr(self.config, "policy_coverage_state_mode", "full_state") or "full_state")
        if mode == "no_state":
            return set()
        if mode == "stale_state":
            return {str(entity_id) for entity_id in candidate.entity_ids[:1] if str(entity_id)}
        if mode == "random_state":
            pool = sorted({str(entity_id) for entity_id in subgraph.candidate_entity_ids if str(entity_id)})
            if not pool:
                return set()
            seed_material = "|".join([
                str(getattr(self.config, "policy_coverage_random_seed", 13)),
                *candidate.entity_ids,
            ])
            seed = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:16], 16)
            count = min(len(candidate.entity_ids), len(pool))
            return set(random.Random(seed).sample(pool, count))
        return {str(entity_id) for entity_id in candidate.entity_ids if str(entity_id)}

    @staticmethod
    def _normalized_doc_embedding(doc_id: str, store: DocumentGraphStore) -> np.ndarray | None:
        if doc_id not in store.doc_embeddings:
            return None
        embedding = np.asarray(store.doc_embeddings[doc_id], dtype=np.float32)
        norm = float(np.linalg.norm(embedding))
        if norm <= 0.0:
            return None
        return embedding / norm

    def _max_doc_similarity_to_state(
        self,
        next_doc_id: str,
        state_doc_ids: set[str],
        store: DocumentGraphStore,
    ) -> float:
        next_embedding = self._normalized_doc_embedding(next_doc_id, store)
        if next_embedding is None:
            return 0.0
        return max(
            (
                float(np.dot(next_embedding, state_embedding))
                for doc_id in state_doc_ids
                for state_embedding in [self._normalized_doc_embedding(doc_id, store)]
                if state_embedding is not None
            ),
            default=0.0,
        )

    @staticmethod
    def _doc_entity_ids(doc_id: str, store: DocumentGraphStore) -> set[str]:
        node_id = doc_node_id(doc_id)
        if node_id not in store.graph:
            return set()
        return {
            store.unwrap_node_id(neighbor)
            for neighbor in store.graph.neighbors(node_id)
            if is_entity_node(neighbor)
        }

    def _seed_cluster_for_doc(
        self,
        doc_id: str,
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
    ) -> str:
        seed_doc_ids = [str(seed_doc_id) for seed_doc_id in subgraph.seed_doc_ids if str(seed_doc_id)]
        if not seed_doc_ids:
            return ""
        if doc_id in seed_doc_ids:
            return doc_id

        doc_entities = self._doc_entity_ids(doc_id, store)
        if not doc_entities:
            return ""

        best_seed = ""
        best_overlap = 0
        best_seed_score = float("-inf")
        for seed_doc_id in seed_doc_ids:
            overlap = len(doc_entities & self._doc_entity_ids(seed_doc_id, store))
            seed_score = float(subgraph.seed_scores.get(seed_doc_id, 0.0))
            if (overlap, seed_score) > (best_overlap, best_seed_score):
                best_seed = seed_doc_id
                best_overlap = overlap
                best_seed_score = seed_score
        return best_seed if best_overlap > 0 else ""

    def _covered_seed_clusters(
        self,
        state_doc_ids: set[str],
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
    ) -> set[str]:
        return {
            cluster
            for doc_id in state_doc_ids
            for cluster in [self._seed_cluster_for_doc(doc_id, subgraph, store)]
            if cluster
        }

    def _apply_coverage_state_gate(
        self,
        candidate: _PathCandidate,
        actions: Sequence[dict],
        action_scores: Dict[str, float],
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
    ) -> Dict[str, float]:
        if not bool(getattr(self.config, "policy_coverage_state_enabled", False)):
            return dict(action_scores)

        state_doc_ids = self._coverage_state_doc_ids(candidate, subgraph)
        state_entity_ids = self._coverage_state_entity_ids(candidate, subgraph)
        covered_seed_clusters = self._covered_seed_clusters(state_doc_ids, subgraph, store)
        adjusted = dict(action_scores)
        for action in actions:
            entity_id = str(action.get("entity_id", ""))
            next_doc_id = str(action.get("next_doc_id", ""))
            if not entity_id or not next_doc_id:
                continue

            key = _transition_action_key(entity_id, next_doc_id)
            raw = float(action_scores.get(key, 0.0))
            visited_doc = 1.0 if next_doc_id in state_doc_ids else 0.0
            seen_entity = 1.0 if entity_id in state_entity_ids else 0.0
            semantic_novelty = 1.0 - self._max_doc_similarity_to_state(
                next_doc_id,
                state_doc_ids,
                store,
            )
            new_doc_bonus = 1.0 if next_doc_id not in state_doc_ids else 0.0
            new_entity = 1.0 if entity_id not in state_entity_ids else 0.0
            seed_cluster = self._seed_cluster_for_doc(next_doc_id, subgraph, store)
            new_seed_cluster = 1.0 if seed_cluster and seed_cluster not in covered_seed_clusters else 0.0
            adjusted[key] = (
                raw
                + float(getattr(self.config, "policy_coverage_new_doc_bonus", 0.0)) * new_doc_bonus
                + float(getattr(self.config, "policy_coverage_semantic_novelty_weight", 0.0)) * semantic_novelty
                + float(getattr(self.config, "policy_coverage_new_entity_weight", 0.0)) * new_entity
                + float(getattr(self.config, "policy_coverage_new_seed_cluster_weight", 0.0)) * new_seed_cluster
                + float(getattr(self.config, "policy_coverage_seed_score_weight", 0.0))
                * float(subgraph.seed_scores.get(next_doc_id, 0.0))
                - float(getattr(self.config, "policy_coverage_visited_doc_penalty", 0.0)) * visited_doc
                - float(getattr(self.config, "policy_coverage_seen_entity_penalty", 0.0)) * seen_entity
            )
        return adjusted

    @staticmethod
    def _dedupe_keep_best(candidates: Sequence[_PathCandidate]) -> List[_PathCandidate]:
        best_by_key: Dict[Tuple[str, ...], _PathCandidate] = {}
        for candidate in candidates:
            key = tuple(candidate.node_ids)
            previous = best_by_key.get(key)
            if previous is None or candidate.score > previous.score:
                best_by_key[key] = candidate
        return list(best_by_key.values())

    @staticmethod
    def _terminal_key(candidate: _PathCandidate) -> Tuple[str, str]:
        terminal = candidate.node_ids[-1]
        if is_doc_node(terminal):
            return ("doc", candidate.doc_ids[-1] if candidate.doc_ids else terminal)
        return ("entity", candidate.entity_ids[-1] if candidate.entity_ids else terminal)

    @staticmethod
    def _doc_signature(candidate: _PathCandidate) -> Tuple[str, ...]:
        return tuple(candidate.doc_ids)

    def _dedupe_by_doc_signature_keep_best(
        self,
        candidates: Sequence[_PathCandidate],
    ) -> List[_PathCandidate]:
        best_by_doc_signature: Dict[Tuple[str, ...], _PathCandidate] = {}
        for candidate in candidates:
            signature = self._doc_signature(candidate)
            previous = best_by_doc_signature.get(signature)
            if previous is None or candidate.score > previous.score:
                best_by_doc_signature[signature] = candidate
        return list(best_by_doc_signature.values())

    def _select_diverse(
        self,
        candidates: Sequence[_PathCandidate],
        limit: int,
    ) -> List[_PathCandidate]:
        selected: List[_PathCandidate] = []
        seen_terminal_keys: set[Tuple[str, str]] = set()
        overflow: List[_PathCandidate] = []
        for candidate in candidates:
            terminal_key = self._terminal_key(candidate)
            if terminal_key in seen_terminal_keys:
                overflow.append(candidate)
                continue
            selected.append(candidate)
            seen_terminal_keys.add(terminal_key)
            if len(selected) >= limit:
                return selected
        for candidate in overflow:
            selected.append(candidate)
            if len(selected) >= limit:
                break
        return selected

    def _order_candidates_for_selection(
        self,
        candidates: Sequence[_PathCandidate],
    ) -> List[_PathCandidate]:
        if self.temperature > 0.0:
            ordered_ids = self._apply_temperature_sampling(
                neighbors=[str(index) for index in range(len(candidates))],
                scores={str(index): candidate.score for index, candidate in enumerate(candidates)},
                temperature=self.temperature,
            )
            return [candidates[int(index)] for index in ordered_ids]
        return sorted(candidates, key=lambda item: item.score, reverse=True)

    @staticmethod
    def _doc_jaccard(left: _PathCandidate, right: _PathCandidate) -> float:
        left_docs = set(left.doc_ids)
        right_docs = set(right.doc_ids)
        if not left_docs and not right_docs:
            return 0.0
        return len(left_docs & right_docs) / float(len(left_docs | right_docs))

    @staticmethod
    def _new_item_ratio(items: Sequence[str], selected_items: set[str]) -> float:
        if not items:
            return 0.0
        return len([item for item in items if item not in selected_items]) / float(len(items))

    @staticmethod
    def _new_item_count(items: Sequence[str], selected_items: set[str]) -> int:
        return len({item for item in items if item not in selected_items})

    @staticmethod
    def _seed_cluster(candidate: _PathCandidate) -> str:
        return candidate.doc_ids[0] if candidate.doc_ids else ""

    def _coverage_adjusted_score(
        self,
        candidate: _PathCandidate,
        selected: Sequence[_PathCandidate],
    ) -> float:
        selected_doc_ids = {doc_id for path in selected for doc_id in path.doc_ids}
        selected_entity_ids = {entity_id for path in selected for entity_id in path.entity_ids}
        selected_seed_clusters = {self._seed_cluster(path) for path in selected}
        max_sim = max(
            (self._doc_jaccard(candidate, path) for path in selected),
            default=0.0,
        )
        new_doc_ratio = self._new_item_ratio(candidate.doc_ids, selected_doc_ids)
        new_entity_ratio = self._new_item_ratio(candidate.entity_ids, selected_entity_ids)
        new_seed_cluster = 1.0 if self._seed_cluster(candidate) not in selected_seed_clusters else 0.0
        return (
            candidate.score
            - float(getattr(self.config, "path_diversity_lambda", 0.0)) * max_sim
            + float(getattr(self.config, "path_diversity_beta_doc", 0.0)) * new_doc_ratio
            + float(getattr(self.config, "path_diversity_gamma_entity", 0.0)) * new_entity_ratio
            + float(getattr(self.config, "path_diversity_delta_seed", 0.0)) * new_seed_cluster
        )

    def _select_coverage_paths(
        self,
        candidates: Sequence[_PathCandidate],
        limit: int,
    ) -> List[_PathCandidate]:
        remaining = list(candidates)
        selected: List[_PathCandidate] = []
        quota = min(max(0, int(getattr(self.config, "path_diversity_new_doc_quota", 0))), limit)
        score_selected_limit = limit - quota
        while remaining and len(selected) < score_selected_limit:
            best_index, _ = max(
                enumerate(remaining),
                key=lambda item: (
                    self._coverage_adjusted_score(item[1], selected),
                    item[1].score,
                ),
            )
            selected.append(remaining.pop(best_index))
        selected.extend(self._select_new_doc_quota_paths(remaining, selected, quota))
        while remaining and len(selected) < limit:
            best_index, _ = max(
                enumerate(remaining),
                key=lambda item: (
                    self._coverage_adjusted_score(item[1], selected),
                    item[1].score,
                ),
            )
            selected.append(remaining.pop(best_index))
        return selected

    def _select_new_doc_quota_paths(
        self,
        remaining: List[_PathCandidate],
        selected: Sequence[_PathCandidate],
        quota: int,
    ) -> List[_PathCandidate]:
        quota_selected: List[_PathCandidate] = []
        while remaining and len(quota_selected) < quota:
            selected_doc_ids = {
                doc_id
                for path in [*selected, *quota_selected]
                for doc_id in path.doc_ids
            }
            candidates_with_new_docs: list[tuple[int, int, float, float]] = []
            for index, candidate in enumerate(remaining):
                new_doc_count = self._new_item_count(candidate.doc_ids, selected_doc_ids)
                if new_doc_count <= 0:
                    continue
                new_doc_ratio = new_doc_count / float(len(candidate.doc_ids)) if candidate.doc_ids else 0.0
                candidates_with_new_docs.append((index, new_doc_count, new_doc_ratio, candidate.score))
            if not candidates_with_new_docs:
                break
            best_index, _, _, _ = max(
                candidates_with_new_docs,
                key=lambda item: (item[2], item[1], item[3]),
            )
            quota_selected.append(remaining.pop(best_index))
        return quota_selected

    @staticmethod
    def _path_embedding_doc_ids(candidate: _PathCandidate, doc_scope: str) -> Sequence[str]:
        doc_ids = list(candidate.doc_ids)
        if doc_scope == "non_initial" and len(doc_ids) > 1:
            return doc_ids[1:]
        if doc_scope == "terminal" and doc_ids:
            return doc_ids[-1:]
        return doc_ids

    @staticmethod
    def _path_embedding(
        candidate: _PathCandidate,
        store: DocumentGraphStore,
        doc_scope: str = "all",
    ) -> np.ndarray | None:
        embeddings = [
            np.asarray(store.doc_embeddings[doc_id], dtype=np.float32)
            for doc_id in PolicyBeamPathRetriever._path_embedding_doc_ids(candidate, doc_scope)
            if doc_id in store.doc_embeddings
        ]
        if not embeddings:
            return None
        embedding = np.mean(np.stack(embeddings, axis=0), axis=0)
        norm = float(np.linalg.norm(embedding))
        if norm <= 0.0:
            return None
        return embedding / norm

    @staticmethod
    def _embedding_cosine(left: np.ndarray | None, right: np.ndarray | None) -> float:
        if left is None or right is None:
            return 0.0
        return float(np.dot(left, right))

    def _select_path_embedding_mmr_paths(
        self,
        candidates: Sequence[_PathCandidate],
        limit: int,
        store: DocumentGraphStore,
    ) -> List[_PathCandidate]:
        remaining = list(candidates)
        selected: List[_PathCandidate] = []
        doc_scope = str(getattr(self.config, "path_embedding_mmr_doc_scope", "all"))
        embeddings = {
            id(candidate): self._path_embedding(candidate, store, doc_scope=doc_scope)
            for candidate in remaining
        }
        min_score = min((candidate.score for candidate in remaining), default=0.0)
        max_score = max((candidate.score for candidate in remaining), default=0.0)
        score_range = max_score - min_score
        relevance_scores = {
            id(candidate): (
                (candidate.score - min_score) / score_range
                if score_range > 0.0
                else 1.0
            )
            for candidate in remaining
        }
        relevance_weight = min(max(float(getattr(self.config, "path_embedding_mmr_lambda", 0.7)), 0.0), 1.0)

        while remaining and len(selected) < limit:
            best_index, _ = max(
                enumerate(remaining),
                key=lambda item: (
                    relevance_weight * relevance_scores.get(id(item[1]), 0.0)
                    - (1.0 - relevance_weight)
                    * max(
                        (
                            self._embedding_cosine(
                                embeddings.get(id(item[1])),
                                embeddings.get(id(selected_path)),
                            )
                            for selected_path in selected
                        ),
                        default=0.0,
                    ),
                    item[1].score,
                ),
            )
            selected.append(remaining.pop(best_index))
        return selected

    def _select_final_paths(
        self,
        candidates: Sequence[_PathCandidate],
        store: DocumentGraphStore | None = None,
    ) -> List[_PathCandidate]:
        ranked = self._order_candidates_for_selection(
            [
                candidate
                for candidate in candidates
                if candidate.doc_ids
            ]
        )
        if getattr(self.config, "path_embedding_mmr_enabled", False) and store is not None:
            pool_factor = max(1, int(getattr(self.config, "path_embedding_mmr_candidate_pool_factor", 3)))
            pool_limit = self.config.top_paths * pool_factor
            ranked = self._select_diverse(ranked, pool_limit)
            ranked = self._dedupe_by_doc_signature_keep_best(ranked)
            ranked = self._order_candidates_for_selection(ranked)
            return self._select_path_embedding_mmr_paths(ranked, self.config.top_paths, store)

        if not getattr(self.config, "path_diversity_enabled", False):
            ranked = self._select_diverse(ranked, self.config.top_paths * 2)
            ranked = self._dedupe_by_doc_signature_keep_best(ranked)
            ranked = self._order_candidates_for_selection(ranked)
            return ranked[: self.config.top_paths]

        pool_factor = max(1, int(getattr(self.config, "path_diversity_candidate_pool_factor", 3)))
        pool_limit = self.config.top_paths * pool_factor
        ranked = self._select_diverse(ranked, pool_limit)
        ranked = self._dedupe_by_doc_signature_keep_best(ranked)
        ranked = self._order_candidates_for_selection(ranked)
        return self._select_coverage_paths(ranked, self.config.top_paths)

    def _materialize_path(self, candidate: _PathCandidate, store: DocumentGraphStore) -> RetrievedPath:
        doc_ids: List[str] = []
        bridge_entities: List[List[str]] = []
        pending_entities: List[str] = []
        for node_id in candidate.node_ids:
            if is_entity_node(node_id):
                entity_key = store.unwrap_node_id(node_id)
                entity_node = store.entity_nodes.get(entity_key)
                pending_entities.append(entity_node.surface if entity_node is not None else entity_key)
                continue

            doc_id = store.unwrap_node_id(node_id)
            if not doc_ids:
                doc_ids.append(doc_id)
                pending_entities = []
                continue

            doc_ids.append(doc_id)
            bridge_entities.append(pending_entities[: self.config.max_bridge_entities_per_hop])
            pending_entities = []

        return RetrievedPath(
            node_ids=list(candidate.node_ids),
            doc_ids=doc_ids,
            score=candidate.score,
            bridge_entities=bridge_entities,
            transition_scores=list(candidate.transition_scores),
        )

    def _continue_rollout_from_candidate(
        self,
        candidate: _PathCandidate,
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
    ) -> List[RetrievedPath]:
        beams = [candidate]
        finished = {tuple(candidate.node_ids): candidate}
        max_steps = max(1, 2 * self.config.max_path_length - 1)
        for _ in range(len(candidate.node_ids) - 1, max_steps):
            proposed = self._expand_beams(beams, subgraph, store)
            deduped = self._dedupe_keep_best(proposed)
            deduped = self._order_candidates_for_selection(deduped)
            beams = self._select_diverse(deduped, self.config.beam_size)
            for item in beams:
                finished[tuple(item.node_ids)] = item
            if all(len(item.doc_ids) >= self.config.max_path_length for item in beams):
                break
        ranked = self._select_final_paths(list(finished.values()), store=store)
        return [self._materialize_path(item, store) for item in ranked]

    @staticmethod
    def _ranked_gold_utility(
        ranked_doc_ids: Sequence[str],
        gold_doc_ids: Sequence[str],
        metric: str = "coverage",
    ) -> float:
        gold_set = {str(doc_id) for doc_id in gold_doc_ids if str(doc_id)}
        if not gold_set:
            return 0.0
        predicted = [str(doc_id) for doc_id in ranked_doc_ids if str(doc_id)]
        metric = str(metric or "coverage")
        if metric == "coverage":
            return len(set(predicted) & gold_set) / float(len(gold_set))
        if metric == "reciprocal_rank":
            rank_by_doc = {
                doc_id: index
                for index, doc_id in enumerate(predicted, start=1)
                if doc_id not in predicted[: index - 1]
            }
            return sum(
                1.0 / float(rank_by_doc[gold_doc_id])
                for gold_doc_id in gold_set
                if gold_doc_id in rank_by_doc
            ) / float(len(gold_set))
        raise ValueError(f"Unsupported rollout outcome metric: {metric}")

    @staticmethod
    def _rollout_gold_utility(
        ranked_doc_ids: Sequence[str],
        paths: Sequence[RetrievedPath],
        gold_doc_ids: Sequence[str],
        metric: str = "coverage",
        completion_reward_alpha: float = 1.0,
        completion_reward_beta: float = 0.25,
        completion_reward_gamma: float = 0.1,
        completion_redundant_penalty: float = 0.0,
        state_doc_ids: Sequence[str] | None = None,
        action_doc_id: str | None = None,
    ) -> float:
        metric = str(metric or "coverage")
        if metric in {"coverage", "reciprocal_rank"}:
            return PolicyBeamPathRetriever._ranked_gold_utility(
                ranked_doc_ids,
                gold_doc_ids=gold_doc_ids,
                metric=metric,
            )
        gold_set = {str(doc_id) for doc_id in gold_doc_ids if str(doc_id)}
        if not gold_set:
            return 0.0
        if metric == "reachability_rank":
            reached_doc_ids = {
                str(doc_id)
                for path in paths
                for doc_id in path.doc_ids
                if str(doc_id)
            }
            reached_coverage = len(reached_doc_ids & gold_set) / float(len(gold_set))
            ranked_rr = PolicyBeamPathRetriever._ranked_gold_utility(
                ranked_doc_ids,
                gold_doc_ids=gold_doc_ids,
                metric="reciprocal_rank",
            )
            return reached_coverage + 0.1 * ranked_rr
        if metric == "completion":
            predicted_set = {str(doc_id) for doc_id in ranked_doc_ids if str(doc_id)}
            ranked_recall = len(predicted_set & gold_set) / float(len(gold_set))
            full_support = 1.0 if gold_set.issubset(predicted_set) else 0.0
            reached_doc_ids = {
                str(doc_id)
                for path in paths
                for doc_id in path.doc_ids
                if str(doc_id)
            }
            reached_recall = len(reached_doc_ids & gold_set) / float(len(gold_set))
            return (
                float(completion_reward_alpha) * full_support
                + float(completion_reward_beta) * ranked_recall
                + float(completion_reward_gamma) * reached_recall
            )
        if metric == "path_completion":
            predicted_set = {str(doc_id) for doc_id in ranked_doc_ids if str(doc_id)}
            ranked_recall = len(predicted_set & gold_set) / float(len(gold_set))
            reached_doc_ids = {
                str(doc_id)
                for path in paths
                for doc_id in path.doc_ids
                if str(doc_id)
            }
            reached_recall = len(reached_doc_ids & gold_set) / float(len(gold_set))
            full_support = 1.0 if gold_set.issubset(reached_doc_ids) else 0.0
            return (
                float(completion_reward_alpha) * full_support
                + float(completion_reward_beta) * ranked_recall
                + float(completion_reward_gamma) * reached_recall
            )
        if metric == "support_delta":
            reached_doc_ids = {
                str(doc_id)
                for path in paths
                for doc_id in path.doc_ids
                if str(doc_id)
            }
            reached_recall = len(reached_doc_ids & gold_set) / float(len(gold_set))
            full_support = 1.0 if gold_set.issubset(reached_doc_ids) else 0.0
            state_doc_set = {str(doc_id) for doc_id in (state_doc_ids or []) if str(doc_id)}
            action_doc = str(action_doc_id or "")
            new_gold = 1.0 if action_doc in (gold_set - state_doc_set) else 0.0
            redundant_step = 1.0 if action_doc and new_gold <= 0.0 else 0.0
            return (
                float(completion_reward_alpha) * full_support
                + float(completion_reward_beta) * reached_recall
                + float(completion_reward_gamma) * new_gold
                - float(completion_redundant_penalty) * redundant_step
            )
        raise ValueError(f"Unsupported rollout outcome metric: {metric}")

    @staticmethod
    def _state_support_utility(
        doc_ids: Sequence[str],
        gold_doc_ids: Sequence[str],
        completion_reward_alpha: float = 1.0,
        completion_reward_beta: float = 0.25,
    ) -> float:
        gold_set = {str(doc_id) for doc_id in gold_doc_ids if str(doc_id)}
        if not gold_set:
            return 0.0
        doc_set = {str(doc_id) for doc_id in doc_ids if str(doc_id)}
        recall = len(doc_set & gold_set) / float(len(gold_set))
        full_support = 1.0 if gold_set.issubset(doc_set) else 0.0
        return float(completion_reward_alpha) * full_support + float(completion_reward_beta) * recall

    def rollout_transition_action_outcomes(
        self,
        trace: TransitionBeamStateTrace,
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
        gold_doc_ids: Sequence[str],
        doc_ranker,
        top_k: int = 10,
        outcome_metric: str = "coverage",
        completion_reward_alpha: float = 1.0,
        completion_reward_beta: float = 0.25,
        completion_reward_gamma: float = 0.1,
        completion_redundant_penalty: float = 0.0,
    ) -> Dict[str, float]:
        gold_set = {str(doc_id) for doc_id in gold_doc_ids if str(doc_id)}
        if not gold_set:
            return {}

        outcomes: Dict[str, float] = {}
        for action in trace.actions:
            entity_id = str(action.get("entity_id", ""))
            next_doc_id = str(action.get("next_doc_id", ""))
            if not entity_id or not next_doc_id:
                continue
            key = _transition_action_key(entity_id, next_doc_id)
            score = float(trace.action_scores.get(key, 0.0))
            candidate = _PathCandidate(
                node_ids=[*trace.node_ids, entity_node_id(entity_id), doc_node_id(next_doc_id)],
                doc_ids=[*trace.doc_ids, next_doc_id],
                entity_ids=[*trace.entity_ids, entity_id],
                score=score,
                transition_scores=[score],
            )
            paths = self._continue_rollout_from_candidate(candidate, subgraph, store)
            ranked_docs = doc_ranker.rank(
                seed_scores=subgraph.seed_scores,
                paths=paths,
                store=store,
                subgraph=subgraph,
                top_k=int(top_k),
            )
            outcomes[key] = self._rollout_gold_utility(
                [doc.doc_id for doc in ranked_docs[: int(top_k)]],
                paths=paths,
                gold_doc_ids=gold_doc_ids,
                metric=outcome_metric,
                completion_reward_alpha=completion_reward_alpha,
                completion_reward_beta=completion_reward_beta,
                completion_reward_gamma=completion_reward_gamma,
                completion_redundant_penalty=completion_redundant_penalty,
                state_doc_ids=trace.doc_ids,
                action_doc_id=next_doc_id,
            )
        return outcomes

    def rollout_transition_state_outcome(
        self,
        trace: TransitionBeamStateTrace,
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
        gold_doc_ids: Sequence[str],
        doc_ranker,
        top_k: int = 10,
        outcome_metric: str = "coverage",
        completion_reward_alpha: float = 1.0,
        completion_reward_beta: float = 0.25,
        completion_reward_gamma: float = 0.1,
        completion_redundant_penalty: float = 0.0,
    ) -> float:
        gold_set = {str(doc_id) for doc_id in gold_doc_ids if str(doc_id)}
        if not gold_set:
            return 0.0
        if str(outcome_metric or "") == "support_delta":
            return self._state_support_utility(
                trace.doc_ids,
                gold_doc_ids=gold_doc_ids,
                completion_reward_alpha=completion_reward_alpha,
                completion_reward_beta=completion_reward_beta,
            )

        candidate = _PathCandidate(
            node_ids=list(trace.node_ids),
            doc_ids=list(trace.doc_ids),
            entity_ids=list(trace.entity_ids),
            score=0.0,
            transition_scores=[],
        )
        paths = self._continue_rollout_from_candidate(candidate, subgraph, store)
        ranked_docs = doc_ranker.rank(
            seed_scores=subgraph.seed_scores,
            paths=paths,
            store=store,
            subgraph=subgraph,
            top_k=int(top_k),
        )
        return self._rollout_gold_utility(
            [doc.doc_id for doc in ranked_docs[: int(top_k)]],
            paths=paths,
            gold_doc_ids=gold_doc_ids,
            metric=outcome_metric,
            completion_reward_alpha=completion_reward_alpha,
            completion_reward_beta=completion_reward_beta,
            completion_reward_gamma=completion_reward_gamma,
        )

    def retrieve(self, subgraph: QuerySubgraph, store: DocumentGraphStore) -> List[RetrievedPath]:
        if not subgraph.seed_node_ids:
            return []

        seed_node_ids = sorted(
            subgraph.seed_node_ids,
            key=lambda node_id: self.scorer.score_seed(node_id, subgraph, store),
            reverse=True,
        )
        beams = [
            _PathCandidate(
                node_ids=[node_id],
                doc_ids=[store.unwrap_node_id(node_id)] if is_doc_node(node_id) else [],
                entity_ids=[store.unwrap_node_id(node_id)] if is_entity_node(node_id) else [],
                score=self.scorer.score_seed(node_id, subgraph, store),
            )
            for node_id in seed_node_ids[: self.config.beam_size]
        ]
        finished = {tuple(candidate.node_ids): candidate for candidate in beams}

        max_steps = max(1, 2 * self.config.max_path_length - 1)
        for _ in range(1, max_steps):
            proposed = self._expand_beams(beams, subgraph, store)
            deduped = self._dedupe_keep_best(proposed)
            deduped = self._order_candidates_for_selection(deduped)
            beams = self._select_diverse(deduped, self.config.beam_size)
            for candidate in beams:
                finished[tuple(candidate.node_ids)] = candidate

        ranked = self._select_final_paths(list(finished.values()), store=store)
        return [self._materialize_path(candidate, store) for candidate in ranked]

    def retrieve_many(
        self,
        subgraphs: Sequence[QuerySubgraph],
        stores: Sequence[DocumentGraphStore],
    ) -> List[List[RetrievedPath]]:
        """Retrieve several query contexts while batching policy scorer calls."""
        if len(subgraphs) != len(stores):
            raise ValueError("subgraphs and stores must have the same length")
        if not subgraphs:
            return []

        contexts = []
        results: List[List[RetrievedPath] | None] = [None for _ in subgraphs]
        for index, (subgraph, store) in enumerate(zip(subgraphs, stores)):
            if not subgraph.seed_node_ids:
                results[index] = []
                continue
            seed_node_ids = sorted(
                subgraph.seed_node_ids,
                key=lambda node_id: self.scorer.score_seed(node_id, subgraph, store),
                reverse=True,
            )
            beams = [
                _PathCandidate(
                    node_ids=[node_id],
                    doc_ids=[store.unwrap_node_id(node_id)] if is_doc_node(node_id) else [],
                    entity_ids=[store.unwrap_node_id(node_id)] if is_entity_node(node_id) else [],
                    score=self.scorer.score_seed(node_id, subgraph, store),
                )
                for node_id in seed_node_ids[: self.config.beam_size]
            ]
            contexts.append(
                {
                    "index": index,
                    "subgraph": subgraph,
                    "store": store,
                    "beams": beams,
                    "finished": {tuple(candidate.node_ids): candidate for candidate in beams},
                }
            )

        max_steps = max(1, 2 * self.config.max_path_length - 1)
        for _ in range(1, max_steps):
            if not contexts:
                break
            proposed_by_context: Dict[int, List[_PathCandidate]] = {
                int(context["index"]): []
                for context in contexts
            }
            batch_plans = []
            transition_batch_plans = []

            for context in contexts:
                context_index = int(context["index"])
                subgraph = context["subgraph"]
                store = context["store"]
                proposed = proposed_by_context[context_index]
                for candidate in context["beams"]:
                    if len(candidate.doc_ids) >= self.config.max_path_length:
                        proposed.append(candidate)
                        continue

                    last_node_id = candidate.node_ids[-1]
                    use_transition_policy = (
                        self.use_policy
                        and getattr(self.config, "policy_action_mode", "entity") == "entity_doc_pair"
                        and hasattr(self.policy_scorer, "score_action_batches")
                        and is_doc_node(last_node_id)
                    )
                    if use_transition_policy:
                        current_doc_id = store.unwrap_node_id(last_node_id)
                        path_history = self._policy_path_history(candidate, store)
                        actions = self._transition_actions_for_doc(
                            current_doc_id=current_doc_id,
                            candidate=candidate,
                            subgraph=subgraph,
                            store=store,
                        )
                        if actions:
                            transition_batch_plans.append({
                                "context_index": context_index,
                                "candidate": candidate,
                                "actions": actions,
                                "subgraph": subgraph,
                                "store": store,
                                "request": {
                                    "query_text": subgraph.query.text,
                                    "current_doc_id": current_doc_id,
                                    "current_doc_text": document_state_text(current_doc_id, store),
                                    "current_doc_item": document_state_item(current_doc_id, store),
                                    "candidate_actions": actions,
                                    "path_history": path_history,
                                    "path_doc_texts": path_doc_state_texts(path_history, store),
                                    "path_doc_items": path_doc_state_items(path_history, store),
                                    "path_entity_items": path_entity_state_items(path_history, store),
                                },
                            })
                            continue
                        proposed.append(candidate)
                        continue

                    neighbors = self._candidate_neighbors(last_node_id, candidate, subgraph, store)
                    use_batch_policy = (
                        self.use_policy
                        and hasattr(self.policy_scorer, "score_entity_batches")
                        and getattr(self.config, "policy_action_mode", "entity") == "entity"
                        and is_doc_node(last_node_id)
                        and bool(neighbors)
                    )
                    if use_batch_policy:
                        entity_neighbors = [n for n in neighbors if is_entity_node(n)]
                        doc_neighbors = [n for n in neighbors if is_doc_node(n)]
                        if entity_neighbors:
                            entity_ids = [store.unwrap_node_id(n) for n in entity_neighbors]
                            current_doc_id = store.unwrap_node_id(last_node_id)
                            path_history = self._policy_path_history(candidate, store)
                            batch_plans.append({
                                "context_index": context_index,
                                "candidate": candidate,
                                "node_id": last_node_id,
                                "neighbors": neighbors,
                                "entity_neighbors": entity_neighbors,
                                "doc_neighbors": doc_neighbors,
                                "entity_ids": entity_ids,
                                "subgraph": subgraph,
                                "store": store,
                                "request": {
                                    "query_text": subgraph.query.text,
                                    "current_doc_id": current_doc_id,
                                    "current_doc_text": document_state_text(current_doc_id, store),
                                    "current_doc_item": document_state_item(current_doc_id, store),
                                    "candidate_entities": entity_ids,
                                    "candidate_entity_items": [
                                        entity_state_item(entity_id, store)
                                        for entity_id in entity_ids
                                    ],
                                    "path_history": path_history,
                                    "path_doc_texts": path_doc_state_texts(path_history, store),
                                    "path_doc_items": path_doc_state_items(path_history, store),
                                    "path_entity_items": path_entity_state_items(path_history, store),
                                },
                            })
                            continue

                    neighbors = self._top_neighbors(last_node_id, candidate, subgraph, store)
                    self._append_expansions(
                        proposed=proposed,
                        candidate=candidate,
                        neighbors=neighbors,
                        subgraph=subgraph,
                        store=store,
                    )

            if batch_plans:
                policy_results = self.policy_scorer.score_entity_batches(
                    [plan["request"] for plan in batch_plans]
                )
                for plan, policy_scores in zip(batch_plans, policy_results):
                    neighbors = self._rank_neighbors_with_policy_scores(
                        node_id=plan["node_id"],
                        neighbors=plan["neighbors"],
                        entity_neighbors=plan["entity_neighbors"],
                        doc_neighbors=plan["doc_neighbors"],
                        entity_ids=plan["entity_ids"],
                        policy_scores=policy_scores,
                        subgraph=plan["subgraph"],
                        store=plan["store"],
                    )
                    self._append_expansions(
                        proposed=proposed_by_context[int(plan["context_index"])],
                        candidate=plan["candidate"],
                        neighbors=neighbors,
                        subgraph=plan["subgraph"],
                        store=plan["store"],
                    )

            if transition_batch_plans:
                policy_results = self.policy_scorer.score_action_batches(
                    [plan["request"] for plan in transition_batch_plans]
                )
                for plan, policy_scores in zip(transition_batch_plans, policy_results):
                    adjusted_scores = self._apply_coverage_state_gate(
                        candidate=plan["candidate"],
                        actions=plan["actions"],
                        action_scores=policy_scores,
                        subgraph=plan["subgraph"],
                        store=plan["store"],
                    )
                    self._append_transition_action_expansions(
                        proposed=proposed_by_context[int(plan["context_index"])],
                        candidate=plan["candidate"],
                        actions=plan["actions"],
                        action_scores=adjusted_scores,
                    )

            next_contexts = []
            for context in contexts:
                context_index = int(context["index"])
                proposed = proposed_by_context[context_index]
                if not proposed:
                    continue
                deduped = self._dedupe_keep_best(proposed)
                deduped = self._order_candidates_for_selection(deduped)
                beams = self._select_diverse(deduped, self.config.beam_size)
                context["beams"] = beams
                for candidate in beams:
                    context["finished"][tuple(candidate.node_ids)] = candidate
                next_contexts.append(context)
            contexts = next_contexts

        for context in contexts:
            index = int(context["index"])
            store = context["store"]
            ranked = self._select_final_paths(list(context["finished"].values()), store=store)
            results[index] = [self._materialize_path(candidate, store) for candidate in ranked]

        return [paths if paths is not None else [] for paths in results]

    def trace_transition_beam_states(
        self,
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
        max_states: int | None = None,
        min_trace_doc_count: int = 1,
    ) -> List[TransitionBeamStateTrace]:
        if not subgraph.seed_node_ids:
            return []
        if max_states is not None and int(max_states) <= 0:
            return []

        seed_node_ids = sorted(
            subgraph.seed_node_ids,
            key=lambda node_id: self.scorer.score_seed(node_id, subgraph, store),
            reverse=True,
        )
        beams = [
            _PathCandidate(
                node_ids=[node_id],
                doc_ids=[store.unwrap_node_id(node_id)] if is_doc_node(node_id) else [],
                entity_ids=[store.unwrap_node_id(node_id)] if is_entity_node(node_id) else [],
                score=self.scorer.score_seed(node_id, subgraph, store),
            )
            for node_id in seed_node_ids[: self.config.beam_size]
        ]

        traces: List[TransitionBeamStateTrace] = []
        max_steps = max(1, 2 * self.config.max_path_length - 1)
        for _ in range(1, max_steps):
            proposed = self._expand_beams(
                beams,
                subgraph,
                store,
                trace_collector=traces,
                max_trace_states=max_states,
                min_trace_doc_count=min_trace_doc_count,
            )
            if max_states is not None and len(traces) >= int(max_states):
                return traces
            deduped = self._dedupe_keep_best(proposed)
            deduped = self._order_candidates_for_selection(deduped)
            beams = self._select_diverse(deduped, self.config.beam_size)

        return traces

    def _expand_beams(
        self,
        beams: List[_PathCandidate],
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
        trace_collector: List[TransitionBeamStateTrace] | None = None,
        max_trace_states: int | None = None,
        min_trace_doc_count: int = 1,
    ) -> List[_PathCandidate]:
        proposed: List[_PathCandidate] = []
        batch_plans = []
        transition_batch_plans = []
        for candidate in beams:
            if len(candidate.doc_ids) >= self.config.max_path_length:
                proposed.append(candidate)
                continue

            last_node_id = candidate.node_ids[-1]
            use_transition_policy = (
                self.use_policy
                and getattr(self.config, "policy_action_mode", "entity") == "entity_doc_pair"
                and hasattr(self.policy_scorer, "score_action_batches")
                and is_doc_node(last_node_id)
            )
            if use_transition_policy:
                current_doc_id = store.unwrap_node_id(last_node_id)
                path_history = self._policy_path_history(candidate, store)
                actions = self._transition_actions_for_doc(
                    current_doc_id=current_doc_id,
                    candidate=candidate,
                    subgraph=subgraph,
                    store=store,
                )
                if actions:
                    transition_batch_plans.append({
                        "candidate": candidate,
                        "actions": actions,
                        "request": {
                            "query_text": subgraph.query.text,
                            "current_doc_id": current_doc_id,
                            "current_doc_text": document_state_text(current_doc_id, store),
                            "current_doc_item": document_state_item(current_doc_id, store),
                            "candidate_actions": actions,
                            "path_history": path_history,
                            "path_doc_texts": path_doc_state_texts(path_history, store),
                            "path_doc_items": path_doc_state_items(path_history, store),
                            "path_entity_items": path_entity_state_items(path_history, store),
                        },
                    })
                    continue
                proposed.append(candidate)
                continue

            neighbors = self._candidate_neighbors(last_node_id, candidate, subgraph, store)
            use_batch_policy = (
                self.use_policy
                and hasattr(self.policy_scorer, "score_entity_batches")
                and getattr(self.config, "policy_action_mode", "entity") == "entity"
                and is_doc_node(last_node_id)
                and bool(neighbors)
            )
            if use_batch_policy:
                entity_neighbors = [n for n in neighbors if is_entity_node(n)]
                doc_neighbors = [n for n in neighbors if is_doc_node(n)]
                if entity_neighbors:
                    entity_ids = [store.unwrap_node_id(n) for n in entity_neighbors]
                    current_doc_id = store.unwrap_node_id(last_node_id)
                    path_history = self._policy_path_history(candidate, store)
                    batch_plans.append({
                        "candidate": candidate,
                        "node_id": last_node_id,
                        "neighbors": neighbors,
                        "entity_neighbors": entity_neighbors,
                        "doc_neighbors": doc_neighbors,
                        "entity_ids": entity_ids,
                        "request": {
                            "query_text": subgraph.query.text,
                            "current_doc_id": current_doc_id,
                            "current_doc_text": document_state_text(current_doc_id, store),
                            "current_doc_item": document_state_item(current_doc_id, store),
                            "candidate_entities": entity_ids,
                            "candidate_entity_items": [
                                entity_state_item(entity_id, store)
                                for entity_id in entity_ids
                            ],
                            "path_history": path_history,
                            "path_doc_texts": path_doc_state_texts(path_history, store),
                            "path_doc_items": path_doc_state_items(path_history, store),
                            "path_entity_items": path_entity_state_items(path_history, store),
                        },
                    })
                    continue

            neighbors = self._top_neighbors(last_node_id, candidate, subgraph, store)
            self._append_expansions(
                proposed=proposed,
                candidate=candidate,
                neighbors=neighbors,
                subgraph=subgraph,
                store=store,
            )

        if batch_plans:
            policy_results = self.policy_scorer.score_entity_batches(
                [plan["request"] for plan in batch_plans]
            )
            for plan, policy_scores in zip(batch_plans, policy_results):
                neighbors = self._rank_neighbors_with_policy_scores(
                    node_id=plan["node_id"],
                    neighbors=plan["neighbors"],
                    entity_neighbors=plan["entity_neighbors"],
                    doc_neighbors=plan["doc_neighbors"],
                    entity_ids=plan["entity_ids"],
                    policy_scores=policy_scores,
                    subgraph=subgraph,
                    store=store,
                )
                self._append_expansions(
                    proposed=proposed,
                    candidate=plan["candidate"],
                    neighbors=neighbors,
                    subgraph=subgraph,
                    store=store,
                )
        if transition_batch_plans:
            policy_results = self.policy_scorer.score_action_batches(
                [plan["request"] for plan in transition_batch_plans]
            )
            for plan, policy_scores in zip(transition_batch_plans, policy_results):
                adjusted_scores = self._apply_coverage_state_gate(
                    candidate=plan["candidate"],
                    actions=plan["actions"],
                    action_scores=policy_scores,
                    subgraph=subgraph,
                    store=store,
                )
                if (
                    trace_collector is not None
                    and (
                        max_trace_states is None
                        or len(trace_collector) < int(max_trace_states)
                    )
                    and len(plan["candidate"].doc_ids) >= max(1, int(min_trace_doc_count))
                ):
                    candidate = plan["candidate"]
                    trace_collector.append(
                        TransitionBeamStateTrace(
                            question_text=str(plan["request"].get("query_text", "")),
                            current_doc_id=str(plan["request"].get("current_doc_id", "")),
                            node_ids=list(candidate.node_ids),
                            doc_ids=list(candidate.doc_ids),
                            entity_ids=list(candidate.entity_ids),
                            path_history=list(plan["request"].get("path_history", [])),
                            actions=[dict(action) for action in plan["actions"]],
                            action_scores={
                                str(key): float(value)
                                for key, value in dict(adjusted_scores).items()
                            },
                        )
                    )
                self._append_transition_action_expansions(
                    proposed=proposed,
                    candidate=plan["candidate"],
                    actions=plan["actions"],
                    action_scores=adjusted_scores,
                )
        return proposed
