from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
from typing import Dict, Iterable, List
from brie_rag.schemas import DocumentGraphStore, is_doc_node, is_entity_node

from brie_rag.config import RetrievalConfig
from brie_rag.schemas import QuerySubgraph, RankedDocument, RetrievedPath
from brie_rag.utils.text import canonicalize_for_match, normalize_text


@dataclass
class RecallFirstDocRanker:
    config: RetrievalConfig
    _title_profile_cache: Dict[int, Dict[str, tuple[str, int]]] = field(default_factory=dict, init=False, repr=False)

    def _anchor_neighbor_title_bonus(
        self,
        doc_id: str,
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
        seed_entity_id_set: set[str] | None = None,
    ) -> tuple[float, float]:
        doc_entities = store.doc_entity_terms.get(doc_id, [])
        if not doc_entities:
            return 0.0, 0.0
        seed_entity_id_set = seed_entity_id_set if seed_entity_id_set is not None else set(subgraph.seed_entity_ids)
        entity_seed_mass = sum(float(subgraph.entity_seed_scores.get(entity_id, 0.0)) for entity_id in doc_entities)
        seed_entity_hits = sum(1.0 for entity_id in doc_entities if entity_id in seed_entity_id_set)
        return entity_seed_mass, seed_entity_hits

    def _bridge_seed_docs(
        self,
        per_doc: Dict[str, Dict[str, float]],
        seed_scores: Dict[str, float],
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
    ) -> None:
        """Multi-round bridge diffusion with noise control"""

        if self.config.bridge_rounds <= 1:
            # Single round (original behavior)
            self._bridge_single_round(per_doc, seed_scores, subgraph, store, weight=1.0)
        else:
            # Multi-round bridge diffusion
            self._bridge_multi_round(per_doc, seed_scores, subgraph, store)

    def _bridge_single_round(
        self,
        per_doc: Dict[str, Dict[str, float]],
        seed_scores: Dict[str, float],
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
        weight: float = 1.0,
    ) -> List[tuple[float, str, str]]:
        """
        Single round of bridge diffusion.
        Returns list of (bridge_strength, entity_node_id, seed_doc_id) for next round.
        """
        all_bridge_entities = []

        for seed_doc_id in subgraph.seed_doc_ids[: self.config.seed_top_k]:
            seed_node_id = store.doc_node_id(seed_doc_id)
            if seed_node_id not in subgraph.graph:
                continue

            bridge_entities = []
            for entity_node_id in subgraph.graph.neighbors(seed_node_id):
                if not is_entity_node(entity_node_id):
                    continue
                entity_id = store.unwrap_node_id(entity_node_id)
                entity_df = len(store.entity_to_doc_ids.get(entity_id, []))
                token_count = len(entity_id.split())
                if token_count < 2 and entity_df > 4:
                    continue
                edge_weight = float(subgraph.graph[seed_node_id][entity_node_id].get("weight", 0.0))
                query_bonus = float(subgraph.entity_seed_scores.get(entity_id, 0.0))
                bridge_strength = edge_weight + query_bonus
                bridge_entities.append((bridge_strength, entity_node_id, seed_doc_id))

            bridge_entities.sort(key=lambda item: item[0], reverse=True)
            for bridge_strength, entity_node_id, _ in bridge_entities[: self.config.max_neighbors_per_hop]:
                linked_docs = []
                for doc_node_id in subgraph.graph.neighbors(entity_node_id):
                    if not is_doc_node(doc_node_id):
                        continue
                    doc_id = store.unwrap_node_id(doc_node_id)
                    if doc_id == seed_doc_id:
                        continue
                    linked_docs.append(doc_id)

                linked_docs.sort(
                    key=lambda doc_id: (
                        seed_scores.get(doc_id, 0.0),
                        per_doc.get(doc_id, {}).get("max_path_score", 0.0),
                    ),
                    reverse=True,
                )
                for doc_id in linked_docs[: self.config.max_neighbors_per_hop]:
                    title_match = 1.0 if normalize_text(store.documents[doc_id].title) == store.unwrap_node_id(entity_node_id) else 0.0
                    diffused_score = (bridge_strength + 0.1 * float(seed_scores.get(seed_doc_id, 0.0)) + 0.5 * title_match) * weight
                    per_doc[doc_id]["bridge_score"] = max(
                        per_doc[doc_id]["bridge_score"],
                        diffused_score,
                    )
                    per_doc[doc_id]["bridge_hits"] += 1.0
                    per_doc[doc_id]["bridge_title_match"] = max(per_doc[doc_id]["bridge_title_match"], title_match)

                # Collect for next round
                all_bridge_entities.append((bridge_strength, entity_node_id, seed_doc_id))

        return all_bridge_entities

    def _bridge_multi_round(
        self,
        per_doc: Dict[str, Dict[str, float]],
        seed_scores: Dict[str, float],
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
    ) -> None:
        """Multi-round bridge diffusion with conservative expansion"""

        # Round 1: Standard bridge diffusion
        round1_entities = self._bridge_single_round(per_doc, seed_scores, subgraph, store, weight=1.0)
        # Round 2+: Conservative expansion
        current_entities = round1_entities
        weight = 1.0

        for round_idx in range(2, self.config.bridge_rounds + 1):
            # Decay weight
            weight *= self.config.bridge_round_weight_decay

            # Filter: only keep high-confidence entities
            threshold = self.config.bridge_round_confidence_threshold
            high_conf_entities = [
                (strength, entity_node_id, seed_doc_id)
                for strength, entity_node_id, seed_doc_id in current_entities
                if strength >= threshold
            ]

            # Sort and take top-k
            high_conf_entities.sort(key=lambda x: x[0], reverse=True)
            high_conf_entities = high_conf_entities[:self.config.bridge_round_top_k]

            if not high_conf_entities:
                break  # No more entities to expand

            # Expand from these entities
            next_round_entities = []
            for bridge_strength, entity_node_id, original_seed_doc_id in high_conf_entities:
                # Find documents connected to this entity
                for doc_node_id in subgraph.graph.neighbors(entity_node_id):
                    if not is_doc_node(doc_node_id):
                        continue
                    doc_id = store.unwrap_node_id(doc_node_id)

                    # Avoid immediately returning to the document that exposed
                    # this bridge, but still allow already-ranked candidates to
                    # receive deeper bridge evidence.
                    if doc_id == original_seed_doc_id:
                        continue

                    # Diffuse with decayed weight
                    title_match = 1.0 if normalize_text(store.documents[doc_id].title) == store.unwrap_node_id(entity_node_id) else 0.0
                    diffused_score = (bridge_strength + 0.5 * title_match) * weight

                    per_doc[doc_id]["bridge_score"] = max(
                        per_doc[doc_id]["bridge_score"],
                        diffused_score,
                    )
                    per_doc[doc_id]["bridge_hits"] += 1.0
                    per_doc[doc_id]["bridge_title_match"] = max(per_doc[doc_id]["bridge_title_match"], title_match)

                    # Find next-level entities from this doc
                    new_doc_node_id = store.doc_node_id(doc_id)
                    if new_doc_node_id in subgraph.graph:
                        for next_entity_node_id in subgraph.graph.neighbors(new_doc_node_id):
                            if not is_entity_node(next_entity_node_id):
                                continue
                            edge_weight = float(subgraph.graph[new_doc_node_id][next_entity_node_id].get("weight", 0.0))
                            next_round_entities.append((edge_weight, next_entity_node_id, doc_id))

            current_entities = next_round_entities

    def _title_profiles(
        self,
        store: DocumentGraphStore,
    ) -> Dict[str, tuple[str, int]]:
        cache_key = id(store)
        cached = self._title_profile_cache.get(cache_key)
        if cached is not None:
            return cached

        canonical_doc_ids: Dict[str, str] = {}
        text_variants_by_title: Dict[str, set[str]] = defaultdict(set)
        for doc_id, document in store.documents.items():
            title_key = canonicalize_for_match(document.title) or f"doc::{doc_id}"
            canonical_doc_ids.setdefault(title_key, doc_id)
            text_key = canonicalize_for_match(document.text) or f"text::{doc_id}"
            text_variants_by_title[title_key].add(text_key)

        profiles = {
            title_key: (canonical_doc_ids[title_key], len(text_variants_by_title.get(title_key, set())) or 1)
            for title_key in canonical_doc_ids
        }
        self._title_profile_cache[cache_key] = profiles
        return profiles

    def _collapse_duplicate_titles(
        self,
        ranked: List[RankedDocument],
        store: DocumentGraphStore,
    ) -> List[RankedDocument]:
        title_profiles = self._title_profiles(store)
        max_docs_per_varied_title = max(int(self.config.max_docs_per_varied_title), 1)
        merged_by_title: Dict[str, RankedDocument] = {}
        selected: List[RankedDocument] = []
        selected_counts: Dict[str, int] = defaultdict(int)
        observed_counts: Dict[str, int] = defaultdict(int)
        for item in ranked:
            title_key = canonicalize_for_match(store.documents[item.doc_id].title) or f"doc::{item.doc_id}"
            canonical_doc_id, text_variant_count = title_profiles.get(title_key, (item.doc_id, 1))
            observed_counts[title_key] += 1

            if text_variant_count <= 1:
                existing = merged_by_title.get(title_key)
                if existing is None:
                    features = dict(item.features)
                    features["duplicate_title_count"] = 1.0
                    features["title_text_variant_count"] = float(text_variant_count)
                    collapsed = RankedDocument(
                        doc_id=canonical_doc_id,
                        score=item.score,
                        features=features,
                    )
                    merged_by_title[title_key] = collapsed
                    selected.append(collapsed)
                    selected_counts[title_key] = 1
                    continue

                duplicate_count = float(existing.features.get("duplicate_title_count", 1.0)) + 1.0
                if item.score > existing.score:
                    best_features = dict(item.features)
                    best_features["duplicate_title_count"] = duplicate_count
                    best_features["title_text_variant_count"] = float(text_variant_count)
                    existing.score = item.score
                    existing.features = best_features
                else:
                    existing.features["duplicate_title_count"] = duplicate_count
                continue

            if selected_counts[title_key] >= max_docs_per_varied_title:
                continue

            features = dict(item.features)
            features["duplicate_title_count"] = float(observed_counts[title_key])
            features["title_text_variant_count"] = float(text_variant_count)
            selected.append(
                RankedDocument(
                    doc_id=item.doc_id,
                    score=item.score,
                    features=features,
                )
            )
            selected_counts[title_key] += 1

        selected.sort(key=lambda item: item.score, reverse=True)
        return selected

    @staticmethod
    def _empty_features() -> Dict[str, float]:
        return {
            "seed_score": 0.0,
            "max_path_score": 0.0,
            "path_hits": 0.0,
            "anchor_boost": 0.0,
            "entity_seed_mass": 0.0,
            "seed_entity_hits": 0.0,
            "path_entity_mass": 0.0,
            "best_path_rank": float("inf"),
            "bridge_score": 0.0,
            "bridge_hits": 0.0,
            "bridge_title_match": 0.0,
        }

    def _seed_preserve_limit(self, target_top_k: int) -> int:
        return max(
            int(target_top_k) * 4,
            int(self.config.preserve_base_top_k),
            int(self.config.seed_top_k),
            int(self.config.dense_seed_top_k),
            int(self.config.sparse_seed_top_k),
            int(self.config.entity_seed_top_k),
        )

    def _initial_rank_doc_ids(
        self,
        seed_scores: Dict[str, float],
        paths: List[RetrievedPath],
        subgraph: QuerySubgraph,
        store: DocumentGraphStore,
        target_top_k: int,
    ) -> List[str]:
        """Pick the doc subset that can affect ranking while keeping logic simple."""
        seen: set[str] = set()
        doc_ids: List[str] = []

        def add(doc_id: str) -> None:
            if doc_id in seen or doc_id not in store.documents:
                return
            seen.add(doc_id)
            doc_ids.append(doc_id)

        for doc_id in subgraph.candidate_doc_ids:
            add(doc_id)
        for doc_id in subgraph.seed_doc_ids:
            add(doc_id)
        for doc_id in subgraph.anchor_doc_ids:
            add(doc_id)
        for path in paths:
            for doc_id in path.doc_ids:
                add(doc_id)

        seed_limit = self._seed_preserve_limit(target_top_k)
        for doc_id, _ in sorted(seed_scores.items(), key=lambda item: item[1], reverse=True)[:seed_limit]:
            add(doc_id)

        return doc_ids

    @staticmethod
    def _doc_entity_set(doc_id: str, store: DocumentGraphStore) -> set[str]:
        terms = store.doc_entity_terms.get(doc_id, []) or []
        if terms:
            return {str(term) for term in terms if str(term)}
        node_id = store.doc_node_id(doc_id)
        if node_id not in store.graph:
            return set()
        return {
            store.unwrap_node_id(neighbor)
            for neighbor in store.graph.neighbors(node_id)
            if is_entity_node(neighbor)
        }

    def _coverage_score(
        self,
        doc_id: str,
        covered_entities: set[str],
        seed_doc_ids: set[str],
        store: DocumentGraphStore,
    ) -> float:
        if not bool(getattr(self.config, "doc_coverage_aware_enabled", False)):
            return 0.0
        doc_entities = self._doc_entity_set(doc_id, store)
        if not doc_entities:
            return 0.0
        new_cluster = 1.0 if doc_entities - covered_entities else 0.0
        seen_cluster = 1.0 if doc_id not in seed_doc_ids and doc_entities.issubset(covered_entities) else 0.0
        return (
            float(getattr(self.config, "doc_coverage_new_cluster_weight", 0.0)) * new_cluster
            - float(getattr(self.config, "doc_coverage_seen_cluster_penalty", 0.0)) * seen_cluster
        )

    def rank(
        self,
        seed_scores: Dict[str, float],
        paths: Iterable[RetrievedPath],
        store: DocumentGraphStore,
        subgraph: QuerySubgraph,
        top_k: int | None = None,
    ) -> List[RankedDocument]:
        target_top_k = int(top_k or self.config.top_docs)
        paths_list = list(paths)
        rank_doc_ids = self._initial_rank_doc_ids(
            seed_scores=seed_scores,
            paths=paths_list,
            subgraph=subgraph,
            store=store,
            target_top_k=target_top_k,
        )
        per_doc: Dict[str, Dict[str, float]] = defaultdict(self._empty_features)

        for doc_id in rank_doc_ids:
            score = seed_scores.get(doc_id, 0.0)
            per_doc[doc_id]["seed_score"] = float(score)
        seed_entity_id_set = set(subgraph.seed_entity_ids)
        anchor_doc_id_set = set(subgraph.anchor_doc_ids)
        for doc_id in rank_doc_ids:
            entity_seed_mass, seed_entity_hits = self._anchor_neighbor_title_bonus(
                doc_id,
                subgraph,
                store,
                seed_entity_id_set,
            )
            if entity_seed_mass > 0.0 or seed_entity_hits > 0.0 or doc_id in per_doc:
                per_doc[doc_id]["entity_seed_mass"] = entity_seed_mass
                per_doc[doc_id]["seed_entity_hits"] = seed_entity_hits
            if doc_id in anchor_doc_id_set:
                per_doc[doc_id]["anchor_boost"] = 1.0

        for path_rank, path in enumerate(paths_list, start=1):
            seen_in_path = set()
            path_entity_ids = [store.unwrap_node_id(node_id) for node_id in path.node_ids if is_entity_node(node_id)]
            path_entity_mass = sum(float(subgraph.entity_seed_scores.get(entity_id, 0.0)) for entity_id in path_entity_ids)
            for doc_id in path.doc_ids:
                per_doc[doc_id]["max_path_score"] = max(per_doc[doc_id]["max_path_score"], float(path.score))
                if doc_id not in seen_in_path:
                    per_doc[doc_id]["path_hits"] += 1.0
                    per_doc[doc_id]["path_entity_mass"] = max(per_doc[doc_id]["path_entity_mass"], path_entity_mass)
                    per_doc[doc_id]["best_path_rank"] = min(per_doc[doc_id]["best_path_rank"], float(path_rank))
                    seen_in_path.add(doc_id)

        if self.config.use_bridge:
            self._bridge_seed_docs(
                per_doc=per_doc,
                seed_scores=seed_scores,
                subgraph=subgraph,
                store=store,
            )

        ranked: List[RankedDocument] = []
        final_seed_weight = float(self.config.doc_final_seed_weight)
        path_score_weight = float(getattr(self.config, "doc_path_score_weight", 1.0))
        evidence_hits_weight = float(self.config.doc_evidence_hits_weight)
        seed_doc_ids = {str(doc_id) for doc_id in subgraph.seed_doc_ids if str(doc_id)}
        covered_entities = {
            entity_id
            for seed_doc_id in seed_doc_ids
            for entity_id in self._doc_entity_set(seed_doc_id, store)
        }
        for doc_id, features in per_doc.items():
            seed_score = features["seed_score"]
            path_score = features["max_path_score"]
            bridge_score = features["bridge_score"] if self.config.use_bridge else 0.0

            final_seed_score = final_seed_weight * seed_score
            final_path_score = path_score_weight * math.log1p(max(path_score, 0.0))
            final_bridge_score = math.log1p(max(bridge_score, 0.0))
            evidence_hits = max(features["path_hits"], 0.0) + max(features["bridge_hits"], 0.0)
            final_evidence_hits_score = evidence_hits_weight * math.log1p(evidence_hits)
            final_coverage_score = self._coverage_score(
                doc_id=doc_id,
                covered_entities=covered_entities,
                seed_doc_ids=seed_doc_ids,
                store=store,
            )
            score = (
                final_seed_score
                + final_path_score
                + final_bridge_score
                + final_evidence_hits_score
                + final_coverage_score
            )

            ranked.append(
                RankedDocument(
                    doc_id=doc_id,
                    score=score,
                    features={
                        **dict(features),
                        "final_seed_score": final_seed_score,
                        "final_path_score": final_path_score,
                        "final_bridge_score": final_bridge_score,
                        "final_evidence_hits_score": final_evidence_hits_score,
                        "final_coverage_score": final_coverage_score,
                    },
                )
            )

        ranked.sort(key=lambda item: item.score, reverse=True)
        if bool(getattr(self.config, "collapse_duplicate_titles", True)):
            ranked = self._collapse_duplicate_titles(ranked=ranked, store=store)
        return ranked[:target_top_k]
