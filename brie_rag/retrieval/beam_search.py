from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from brie_rag.config import RetrievalConfig
from brie_rag.retrieval.scorer import HeuristicPathScorer
from brie_rag.schemas import DocumentGraphStore, QuerySubgraph, RetrievedPath, is_doc_node, is_entity_node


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


class BeamPathRetriever:
    def __init__(self, config: RetrievalConfig, scorer: HeuristicPathScorer | None = None) -> None:
        self.config = config
        self.scorer = scorer or HeuristicPathScorer(config)

    def _top_neighbors(
        self,
        node_id: str,
        candidate: _PathCandidate,
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
    ) -> List[str]:
        if node_id not in subgraph.graph:
            return []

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

        neighbors = sorted(
            (
                neighbor
                for neighbor in subgraph.graph.neighbors(node_id)
                if neighbor not in candidate.node_ids and store.node_type(neighbor) != store.node_type(node_id)
            ),
            key=neighbor_priority,
            reverse=True,
        )
        return neighbors[: self.config.max_branching_factor]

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
            deduped.sort(key=lambda item: item.score, reverse=True)
            beams = self._select_diverse(deduped, self.config.beam_size)
            for candidate in beams:
                finished[tuple(candidate.node_ids)] = candidate

        ranked = sorted(
            (
                candidate
                for candidate in finished.values()
                if candidate.doc_ids
            ),
            key=lambda item: item.score,
            reverse=True,
        )
        ranked = self._select_diverse(ranked, self.config.top_paths * 2)
        best_by_doc_signature: Dict[Tuple[str, ...], _PathCandidate] = {}
        for candidate in ranked:
            signature = self._doc_signature(candidate)
            previous = best_by_doc_signature.get(signature)
            if previous is None or candidate.score > previous.score:
                best_by_doc_signature[signature] = candidate
        ranked = sorted(best_by_doc_signature.values(), key=lambda item: item.score, reverse=True)
        return [self._materialize_path(candidate, store) for candidate in ranked[: self.config.top_paths]]

    def _expand_beams(
        self,
        beams: List[_PathCandidate],
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
    ) -> List[_PathCandidate]:
        proposed: List[_PathCandidate] = []
        for candidate in beams:
            if len(candidate.doc_ids) >= self.config.max_path_length:
                proposed.append(candidate)
                continue

            last_node_id = candidate.node_ids[-1]
            neighbors = self._top_neighbors(last_node_id, candidate, subgraph, store)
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
        return proposed
