from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Dict, List

import numpy as np

from brie_rag.backends.interfaces import EntityExtractor, TextEmbedder
from brie_rag.config import RetrievalConfig
from brie_rag.indexing.cache import EntityExtractionCache
from brie_rag.schemas import ExtractedEntity
from brie_rag.schemas import DocumentGraphStore, QueryState, QuerySubgraph, doc_node_id, entity_node_id, is_doc_node
from brie_rag.utils.text import (
    canonicalize_for_match,
    detect_query_target_types,
    extract_lexical_terms,
    is_low_signal_title,
    looks_like_person_title,
    normalize_text,
    query_requests_person_doc,
    unique_preserve_order,
)


@dataclass(frozen=True)
class _StoreQueryProfile:
    """Precomputed per-store metadata used by query subgraph construction."""

    doc_ids: List[str]
    doc_embedding_matrix: np.ndarray
    doc_entity_terms: Dict[str, set[str]]
    title_norms: Dict[str, str]
    title_match_norms: Dict[str, str]
    title_match_tokens: Dict[str, set[str]]
    low_signal_titles: Dict[str, bool]
    lexical_doc_index: Dict[str, set[str]]
    entity_order: Dict[str, int]
    entity_tokens: Dict[str, set[str]]
    entity_lexical_index: Dict[str, set[str]]


class QuerySubgraphBuilder:
    _TITLE_QUALIFIER_RE = re.compile(r"\s*\([^)]*\)\s*$")

    def __init__(
        self,
        config: RetrievalConfig,
        extractor: EntityExtractor,
        embedder: TextEmbedder,
        extraction_cache: EntityExtractionCache | None = None,
    ) -> None:
        self.config = config
        self.extractor = extractor
        self.embedder = embedder
        self.extraction_cache = extraction_cache
        self._store_profile_cache: Dict[int, tuple[tuple[int, int], _StoreQueryProfile]] = {}

    def _query_doc_score(
        self,
        dense_score: float,
        sparse_score: float,
        overlap_weight: float,
        low_signal_title: bool,
    ) -> float:
        score = (
            self.config.seed_dense_weight * dense_score
            + self.config.seed_sparse_weight * sparse_score
            + self.config.seed_entity_weight * overlap_weight
        )
        if low_signal_title:
            score *= 0.1
        return score

    def _bm25_idf(self, term: str, store: DocumentGraphStore) -> float:
        num_docs = max(len(store.documents), 1)
        doc_freq = int(store.lexical_doc_freq.get(term, 0))
        return math.log(1.0 + (num_docs - doc_freq + 0.5) / (doc_freq + 0.5))

    def _sparse_query_terms(self, query_text: str, query_entities: List[ExtractedEntity]) -> List[str]:
        query_terms = extract_lexical_terms(query_text)
        entity_terms: List[str] = []
        for entity in query_entities:
            entity_terms.extend(extract_lexical_terms(entity.surface))
            if entity.normalized != entity.surface:
                entity_terms.extend(extract_lexical_terms(entity.normalized))
        return unique_preserve_order([*entity_terms, *query_terms])

    def _sparse_score(self, query_terms: List[str], doc_id: str, store: DocumentGraphStore) -> float:
        if not query_terms:
            return 0.0
        term_freqs = store.doc_term_freqs.get(doc_id, {})
        if not term_freqs:
            return 0.0

        doc_length = float(store.doc_lengths.get(doc_id, 0))
        avg_doc_length = float(store.lexical_avg_doc_length or 0.0)
        norm = 1.0
        if avg_doc_length > 0.0:
            norm = 1.0 - self.config.bm25_b + self.config.bm25_b * (doc_length / avg_doc_length)

        score = 0.0
        for term in query_terms:
            tf = float(term_freqs.get(term, 0))
            if tf <= 0.0:
                continue
            idf = self._bm25_idf(term, store)
            denom = tf + self.config.bm25_k1 * norm
            if denom <= 0.0:
                continue
            score += idf * (tf * (self.config.bm25_k1 + 1.0) / denom)
        return score

    def _get_store_profile(self, store: DocumentGraphStore) -> _StoreQueryProfile:
        """Build once-per-store lookup tables that keep build() readable and fast."""
        cache_key = id(store)
        signature = (len(store.documents), len(store.entity_nodes))
        cached = self._store_profile_cache.get(cache_key)
        if cached is not None and cached[0] == signature:
            return cached[1]

        doc_ids = list(store.documents.keys())
        if doc_ids:
            doc_embedding_matrix = np.vstack(
                [np.asarray(store.doc_embeddings[doc_id], dtype=np.float32) for doc_id in doc_ids]
            )
        else:
            doc_embedding_matrix = np.zeros((0, 0), dtype=np.float32)

        doc_entity_terms: Dict[str, set[str]] = {}
        title_norms: Dict[str, str] = {}
        title_match_norms: Dict[str, str] = {}
        title_match_tokens: Dict[str, set[str]] = {}
        low_signal_titles: Dict[str, bool] = {}
        lexical_doc_index: Dict[str, set[str]] = {}
        for doc_id, document in store.documents.items():
            doc_entity_terms[doc_id] = {entity.normalized for entity in document.entities}
            title_norm = normalize_text(document.title)
            title_match_norm = canonicalize_for_match(document.title)
            title_norms[doc_id] = title_norm
            title_match_norms[doc_id] = title_match_norm
            title_match_tokens[doc_id] = set(title_match_norm.split())
            low_signal_titles[doc_id] = is_low_signal_title(document.title)
            for term, freq in store.doc_term_freqs.get(doc_id, {}).items():
                if freq > 0:
                    lexical_doc_index.setdefault(term, set()).add(doc_id)

        entity_order: Dict[str, int] = {}
        entity_tokens: Dict[str, set[str]] = {}
        entity_lexical_index: Dict[str, set[str]] = {}
        for index, (entity_key, entity_node) in enumerate(store.entity_nodes.items()):
            entity_order[entity_key] = index
            tokens = set(extract_lexical_terms(entity_node.surface))
            entity_tokens[entity_key] = tokens
            for token in tokens:
                entity_lexical_index.setdefault(token, set()).add(entity_key)

        profile = _StoreQueryProfile(
            doc_ids=doc_ids,
            doc_embedding_matrix=doc_embedding_matrix,
            doc_entity_terms=doc_entity_terms,
            title_norms=title_norms,
            title_match_norms=title_match_norms,
            title_match_tokens=title_match_tokens,
            low_signal_titles=low_signal_titles,
            lexical_doc_index=lexical_doc_index,
            entity_order=entity_order,
            entity_tokens=entity_tokens,
            entity_lexical_index=entity_lexical_index,
        )
        self._store_profile_cache[cache_key] = (signature, profile)
        return profile

    def _query_entity_seed_scores(
        self,
        query_entities: List[ExtractedEntity],
        query_terms: List[str],
        store: DocumentGraphStore,
        profile: _StoreQueryProfile,
    ) -> Dict[str, float]:
        scores: Dict[str, float] = {}
        exact_terms = {entity.normalized for entity in query_entities if entity.normalized}
        lexical_terms = set(query_terms)
        candidate_entity_keys = set()
        candidate_entity_keys.update(entity_key for entity_key in exact_terms if entity_key in store.entity_nodes)
        for term in lexical_terms:
            candidate_entity_keys.update(profile.entity_lexical_index.get(term, set()))

        for entity_key in sorted(candidate_entity_keys, key=lambda key: profile.entity_order.get(key, 10**12)):
            entity_node = store.entity_nodes[entity_key]
            score = 0.0
            if entity_key in exact_terms:
                score += float(entity_node.idf)
            entity_tokens = profile.entity_tokens.get(entity_key, set())
            if entity_tokens and lexical_terms:
                overlap = entity_tokens & lexical_terms
                if overlap:
                    score += 0.5 * float(entity_node.idf) * (
                        float(len(overlap)) / float(max(len(entity_tokens), 1))
                    )
            if score > 0.0:
                scores[entity_key] = score
        return scores

    def _neighbor_priority(
        self,
        node_id: str,
        neighbor_id: str,
        store: DocumentGraphStore,
        seed_scores: Dict[str, float],
        entity_seed_scores: Dict[str, float],
        target_types: List["DocType"],
    ) -> float:
        from brie_rag.schemas import DocType

        edge_weight = float(store.graph[node_id][neighbor_id].get("weight", 0.0))
        if is_doc_node(neighbor_id):
            doc_id = store.unwrap_node_id(neighbor_id)
            doc_score = float(seed_scores.get(doc_id, 0.0))
            type_bonus = 0.0
            if target_types and self.config.use_type_aware:
                doc_type = store.document_types.get(doc_id, DocType.GENERIC)
                if doc_type in target_types:
                    type_bonus = self.config.anchor_person_bonus
            return edge_weight + self.config.anchor_neighbor_seed_weight * doc_score + type_bonus
        entity_key = store.unwrap_node_id(neighbor_id)
        return edge_weight + self.config.anchor_neighbor_seed_weight * float(entity_seed_scores.get(entity_key, 0.0))

    @classmethod
    def _person_title_probe(cls, title: str) -> str:
        stripped = cls._TITLE_QUALIFIER_RE.sub("", title or "").strip()
        return canonicalize_for_match(stripped or title)

    @staticmethod
    def _anchor_title_tokens(title_probe: str) -> List[str]:
        return [token for token in title_probe.split() if token]

    @staticmethod
    def _dedupe_doc_ids_by_title(
        doc_ids: List[str],
        store: DocumentGraphStore,
    ) -> List[str]:
        seen_titles = set()
        unique_doc_ids: List[str] = []
        for doc_id in doc_ids:
            title_key = canonicalize_for_match(store.documents[doc_id].title) or f"doc::{doc_id}"
            if title_key in seen_titles:
                continue
            seen_titles.add(title_key)
            unique_doc_ids.append(doc_id)
        return unique_doc_ids

    def _anchor_text_target_seed_scores(
        self,
        seed_doc_ids: List[str],
        target_types: List["DocType"],
        store: DocumentGraphStore,
    ) -> Dict[str, float]:
        from brie_rag.schemas import DocType

        anchor_contexts: List[tuple[str, set[str]]] = []
        for doc_id in self._dedupe_doc_ids_by_title(seed_doc_ids, store)[:4]:
            document = store.documents[doc_id]
            anchor_text = canonicalize_for_match(document.combined_text()[: self.config.anchor_text_char_limit])
            if not anchor_text:
                continue
            anchor_tokens = set(extract_lexical_terms(anchor_text))
            if not anchor_tokens:
                continue
            anchor_contexts.append((anchor_text, anchor_tokens))
        if not anchor_contexts:
            return {}

        scores: Dict[str, float] = {}
        for doc_id, document in store.documents.items():
            if doc_id in seed_doc_ids:
                continue
            doc_type = store.document_types.get(doc_id, DocType.GENERIC)
            if doc_type not in target_types:
                continue

            title_probe = self._person_title_probe(document.title)
            probe_tokens = self._anchor_title_tokens(title_probe)
            if len(probe_tokens) < 2:
                continue
            lexical_tokens = [token for token in probe_tokens if len(token) > 1]
            if not lexical_tokens:
                continue

            best_match = 0.0
            padded_probe = f" {title_probe} "
            title_token_set = set(lexical_tokens)
            for anchor_text, anchor_tokens in anchor_contexts:
                if padded_probe in f" {anchor_text} ":
                    best_match = max(best_match, 2.0 + 0.25 * float(len(probe_tokens)))
                    continue
                if self.config.anchor_text_exact_only:
                    continue

                overlap_ratio = float(len(title_token_set & anchor_tokens)) / float(len(title_token_set))
                if overlap_ratio >= 0.99:
                    best_match = max(best_match, 1.75)
                elif overlap_ratio >= 0.75:
                    best_match = max(best_match, 1.0 + overlap_ratio)
                elif overlap_ratio >= 0.5:
                    best_match = max(best_match, 0.35 + overlap_ratio)

            if best_match > 0.0:
                scores[doc_id] = self.config.anchor_text_match_weight * best_match
        return scores

    def build(self, query_id: str, query_text: str, store: DocumentGraphStore) -> QuerySubgraph:
        store.ensure_document_types()
        profile = self._get_store_profile(store)
        cache_payload = None
        if self.extraction_cache is not None:
            cache_payload = self.extraction_cache.get(
                item_type="query",
                item_id=query_id,
                text=query_text,
                backend_name=self.extractor.name,
            )
        if cache_payload is not None:
            query_entities = [ExtractedEntity(**payload) for payload in cache_payload.get("items", [])]
        else:
            query_entities = self.extractor.extract_query(query_text)
            if self.extraction_cache is not None:
                self.extraction_cache.put(
                    item_type="query",
                    item_id=query_id,
                    text=query_text,
                    backend_name=self.extractor.name,
                    payload={
                        "items": [
                            {
                                "surface": entity.surface,
                                "normalized": entity.normalized,
                                "kind": entity.kind,
                                "score": entity.score,
                                "metadata": entity.metadata,
                            }
                            for entity in query_entities
                        ]
                    },
                )
        query_embedding = self.embedder.embed_texts([query_text])[0]
        query_terms = {entity.normalized for entity in query_entities}
        sparse_query_terms = self._sparse_query_terms(query_text=query_text, query_entities=query_entities)
        query_text_match_norm = canonicalize_for_match(query_text)
        target_types = detect_query_target_types(query_text) if self.config.use_type_aware else []
        seed_candidate_mode = str(
            getattr(self.config, "seed_candidate_mode", "hybrid") or "hybrid"
        )
        if seed_candidate_mode not in {"hybrid", "query_entity_incidence"}:
            raise ValueError(
                "seed_candidate_mode must be 'hybrid' or 'query_entity_incidence'"
            )
        paper_seed_mode = seed_candidate_mode == "query_entity_incidence"
        if paper_seed_mode:
            entity_seed_scores = {
                entity.normalized: float(store.entity_nodes[entity.normalized].idf)
                for entity in query_entities
                if entity.normalized in store.entity_nodes
            }
        else:
            entity_seed_scores = self._query_entity_seed_scores(
                query_entities=query_entities,
                query_terms=sparse_query_terms,
                store=store,
                profile=profile,
            )

        seed_scores: Dict[str, float] = {}
        dense_scores: Dict[str, float] = {}
        sparse_scores: Dict[str, float] = {}
        overlap_scores: Dict[str, float] = {}
        title_match_scores: Dict[str, float] = {}
        anchor_doc_ids: List[str] = []
        query_embedding_arr = np.asarray(query_embedding, dtype=np.float32)
        dense_values = (
            profile.doc_embedding_matrix @ query_embedding_arr
            if profile.doc_embedding_matrix.size
            else np.zeros((0,), dtype=np.float32)
        )
        seed_rule_doc_pool_top_k = int(getattr(self.config, "seed_rule_doc_pool_top_k", 0) or 0)
        seed_rule_doc_pool: set[str] | None = None
        seed_candidate_pool_only = bool(getattr(self.config, "seed_candidate_pool_only", False))
        if paper_seed_mode:
            seed_rule_doc_pool_top_k = 0
            seed_candidate_pool_only = False
        seed_candidate_pool: set[str] | None = set() if seed_candidate_pool_only else None
        if seed_rule_doc_pool_top_k > 0 or seed_candidate_pool_only:
            dense_pool_top_k = seed_rule_doc_pool_top_k if seed_rule_doc_pool_top_k > 0 else int(self.config.dense_seed_top_k)
            top_dense_doc_ids = [
                profile.doc_ids[index]
                for index in np.argsort(dense_values)[::-1][:dense_pool_top_k]
            ]
            seed_rule_doc_pool = set(top_dense_doc_ids)
            lexical_doc_ids: set[str] = set()
            for term in sparse_query_terms:
                lexical_doc_ids.update(profile.lexical_doc_index.get(term, set()))
            seed_rule_doc_pool.update(lexical_doc_ids)
            if seed_candidate_pool is not None:
                seed_candidate_pool.update(top_dense_doc_ids)
                seed_candidate_pool.update(lexical_doc_ids)
                for doc_id in profile.doc_ids:
                    if profile.doc_entity_terms.get(doc_id, set()) & query_terms:
                        seed_candidate_pool.add(doc_id)
                seed_rule_doc_pool.update(seed_candidate_pool)
        for doc_index, doc_id in enumerate(profile.doc_ids):
            dense_score = float(dense_values[doc_index])
            dense_scores[doc_id] = dense_score
            if paper_seed_mode:
                sparse_scores[doc_id] = 0.0
                overlap_scores[doc_id] = 0.0
                title_match_scores[doc_id] = 0.0
                seed_scores[doc_id] = dense_score
                continue
            title_norm = profile.title_norms.get(doc_id, "")
            title_match_norm = profile.title_match_norms.get(doc_id, "")
            title_match_score = 0.0
            low_signal_title = profile.low_signal_titles.get(doc_id, False)
            if title_match_norm and not low_signal_title:
                if title_match_norm in query_text_match_norm:
                    title_match_score = 1.0 + 0.1 * float(len(title_norm.split()))
                    anchor_doc_ids.append(doc_id)
                else:
                    overlap = profile.title_match_tokens.get(doc_id, set()) & set(query_text_match_norm.split())
                    if overlap:
                        title_match_score = float(len(overlap)) / float(max(len(title_match_norm.split()), 1))
            title_match_scores[doc_id] = title_match_score
            if seed_rule_doc_pool is not None and title_match_score > 0.0:
                seed_rule_doc_pool.add(doc_id)
                if seed_candidate_pool is not None:
                    seed_candidate_pool.add(doc_id)
            if seed_rule_doc_pool is not None and doc_id not in seed_rule_doc_pool:
                sparse_scores[doc_id] = 0.0
                overlap_scores[doc_id] = 0.0
                seed_scores[doc_id] = self._query_doc_score(
                    dense_score=dense_score,
                    sparse_score=0.0,
                    overlap_weight=0.0,
                    low_signal_title=low_signal_title,
                )
                continue
            sparse_score = self._sparse_score(
                query_terms=sparse_query_terms,
                doc_id=doc_id,
                store=store,
            )
            sparse_scores[doc_id] = sparse_score
            doc_terms = profile.doc_entity_terms.get(doc_id, set())
            overlap_weight = sum(store.entity_idf.get(term, 0.0) for term in (query_terms & doc_terms))
            overlap_scores[doc_id] = overlap_weight
            seed_scores[doc_id] = self._query_doc_score(
                dense_score=dense_score,
                sparse_score=sparse_score,
                overlap_weight=overlap_weight,
                low_signal_title=low_signal_title,
            )

        dense_seed_ids = [
            doc_id
            for doc_id, _ in sorted(dense_scores.items(), key=lambda item: item[1], reverse=True)[: self.config.dense_seed_top_k]
        ]
        seed_symbolic_merge = bool(getattr(self.config, "seed_symbolic_merge", False))
        if seed_symbolic_merge:
            symbolic_top_k = max(int(self.config.sparse_seed_top_k), int(self.config.entity_seed_top_k))
            symbolic_scores = {
                doc_id: float(sparse_scores.get(doc_id, 0.0)) + float(overlap_scores.get(doc_id, 0.0))
                for doc_id in profile.doc_ids
            }
            sparse_seed_ids = [
                doc_id
                for doc_id, _ in sorted(symbolic_scores.items(), key=lambda item: item[1], reverse=True)[:symbolic_top_k]
                if symbolic_scores[doc_id] > 0.0
            ]
            entity_overlap_seed_ids = []
        else:
            sparse_seed_ids = [
                doc_id
                for doc_id, _ in sorted(sparse_scores.items(), key=lambda item: item[1], reverse=True)[: self.config.sparse_seed_top_k]
                if sparse_scores[doc_id] > 0.0
            ]
            entity_overlap_seed_ids = [
                doc_id
                for doc_id, _ in sorted(overlap_scores.items(), key=lambda item: item[1], reverse=True)[: self.config.entity_seed_top_k]
                if overlap_scores[doc_id] > 0.0
            ]
        anchor_text_seed_ids: List[str] = []
        if not paper_seed_mode and target_types and int(self.config.anchor_text_seed_top_k) > 0:
            if seed_candidate_pool is not None:
                initial_seed_candidates = [
                    doc_id
                    for doc_id in profile.doc_ids
                    if doc_id in seed_candidate_pool
                ]
            else:
                initial_seed_candidates = unique_preserve_order(
                    [*anchor_doc_ids, *sparse_seed_ids, *entity_overlap_seed_ids, *dense_seed_ids]
                )
            initial_seed_doc_ids = sorted(
                initial_seed_candidates,
                key=lambda doc_id: (
                    seed_scores.get(doc_id, 0.0),
                    title_match_scores.get(doc_id, 0.0),
                    sparse_scores.get(doc_id, 0.0),
                    overlap_scores.get(doc_id, 0.0),
                ),
                reverse=True,
            )[: self.config.seed_top_k]
            anchor_text_seed_scores = self._anchor_text_target_seed_scores(
                seed_doc_ids=initial_seed_doc_ids,
                target_types=target_types,
                store=store,
            )
            for doc_id, bonus in anchor_text_seed_scores.items():
                seed_scores[doc_id] = float(seed_scores.get(doc_id, 0.0)) + float(bonus)
            anchor_text_seed_ids = self._dedupe_doc_ids_by_title(
                [
                    doc_id
                    for doc_id, _ in sorted(anchor_text_seed_scores.items(), key=lambda item: item[1], reverse=True)
                ],
                store,
            )[: self.config.anchor_text_seed_top_k]

        if paper_seed_mode:
            incidence_doc_ids = {
                doc_id
                for entity in query_entities
                for doc_id in store.entity_to_doc_ids.get(entity.normalized, [])
            }
            seed_candidates = [
                doc_id for doc_id in profile.doc_ids if doc_id in incidence_doc_ids
            ]
        elif seed_candidate_pool is not None:
            seed_candidate_pool.update(anchor_text_seed_ids)
            seed_candidates = [
                doc_id
                for doc_id in profile.doc_ids
                if doc_id in seed_candidate_pool
            ]
        else:
            seed_candidates = unique_preserve_order(
                [*anchor_doc_ids, *anchor_text_seed_ids, *sparse_seed_ids, *entity_overlap_seed_ids, *dense_seed_ids]
            )
        seed_doc_ids = sorted(
            seed_candidates,
            key=lambda doc_id: (
                seed_scores.get(doc_id, 0.0),
                title_match_scores.get(doc_id, 0.0),
                sparse_scores.get(doc_id, 0.0),
                overlap_scores.get(doc_id, 0.0),
            ),
            reverse=True,
        )[: self.config.seed_top_k]
        seed_entity_ids = [
            entity_key
            for entity_key, _ in sorted(entity_seed_scores.items(), key=lambda item: item[1], reverse=True)[: self.config.entity_seed_top_k]
        ]

        seed_node_ids = unique_preserve_order(
            [*(entity_node_id(entity_key) for entity_key in seed_entity_ids), *(doc_node_id(doc_id) for doc_id in seed_doc_ids)]
        )
        candidate_node_ids = set(seed_node_ids)
        frontier = list(seed_node_ids)
        for _ in range(self.config.expansion_hops):
            next_frontier: List[str] = []
            for node_id in frontier:
                if node_id not in store.graph:
                    continue
                neighbors = sorted(
                    store.graph.neighbors(node_id),
                    key=lambda neighbor: self._neighbor_priority(
                        node_id=node_id,
                        neighbor_id=neighbor,
                        store=store,
                        seed_scores=seed_scores,
                        entity_seed_scores=entity_seed_scores,
                        target_types=target_types,
                    ),
                    reverse=True,
                )[: self.config.max_neighbors_per_hop]
                for neighbor in neighbors:
                    if neighbor not in candidate_node_ids:
                        candidate_node_ids.add(neighbor)
                        next_frontier.append(neighbor)
            frontier = next_frontier

        candidate_doc_ids = sorted(
            store.unwrap_node_id(node_id)
            for node_id in candidate_node_ids
            if is_doc_node(node_id)
        )
        candidate_entity_ids = sorted(
            store.unwrap_node_id(node_id)
            for node_id in candidate_node_ids
            if not is_doc_node(node_id)
        )

        query_state = QueryState(
            query_id=query_id,
            text=query_text,
            entities=query_entities,
            embedding=query_embedding,
        )

        return QuerySubgraph(
            query=query_state,
            graph=store.graph.subgraph(sorted(candidate_node_ids)).copy(),
            seed_node_ids=seed_node_ids,
            seed_doc_ids=seed_doc_ids,
            seed_entity_ids=seed_entity_ids,
            candidate_doc_ids=candidate_doc_ids,
            candidate_entity_ids=candidate_entity_ids,
            seed_scores=seed_scores,
            entity_seed_scores=entity_seed_scores,
            anchor_doc_ids=list(dict.fromkeys(anchor_doc_ids)),
            target_types=target_types,
        )
