from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from brie_rag.config import RetrievalConfig
from brie_rag.schemas import DocumentGraphStore, QuerySubgraph, is_doc_node


@dataclass
class HeuristicPathScorer:
    config: RetrievalConfig

    def score_seed(self, node_id: str, subgraph: QuerySubgraph, store: DocumentGraphStore) -> float:
        if is_doc_node(node_id):
            doc_id = store.unwrap_node_id(node_id)
            return float(subgraph.seed_scores.get(doc_id, 0.0))
        entity_id = store.unwrap_node_id(node_id)
        entity_seed = float(subgraph.entity_seed_scores.get(entity_id, 0.0))
        entity_idf = float(store.entity_idf.get(entity_id, 0.0))
        return entity_seed + 0.25 * entity_idf

    def score_transition(
        self,
        path_node_ids: Sequence[str],
        candidate_node_id: str,
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
        used_entity_ids: set[str],
    ) -> Tuple[float, List[str]]:
        last_node_id = path_node_ids[-1]
        edge_meta = store.edge_metadata(last_node_id, candidate_node_id)
        candidate_key = store.unwrap_node_id(candidate_node_id)

        if is_doc_node(candidate_node_id):
            query_score = float(subgraph.seed_scores.get(candidate_key, 0.0))
        else:
            query_score = float(subgraph.entity_seed_scores.get(candidate_key, 0.0))

        transition_score = edge_meta.weight + query_score

        bridge_entities = edge_meta.shared_entities[: self.config.max_bridge_entities_per_hop]
        return transition_score, bridge_entities
