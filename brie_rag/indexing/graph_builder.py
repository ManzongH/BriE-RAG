from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter, defaultdict
from dataclasses import replace
from typing import Dict, Iterable, List

import networkx as nx

from brie_rag.backends.interfaces import EntityExtractor, TextEmbedder
from brie_rag.config import GraphBuildConfig
from brie_rag.indexing.cache import EntityExtractionCache
from brie_rag.schemas import Document, DocumentGraphStore, EntityNode, ExtractedEntity, doc_node_id, entity_node_id
from brie_rag.utils.text import extract_lexical_terms, is_low_signal_title, normalize_text


class DocumentGraphBuilder:
    def __init__(
        self,
        config: GraphBuildConfig,
        extractor: EntityExtractor,
        embedder: TextEmbedder,
        extraction_cache: EntityExtractionCache | None = None,
    ) -> None:
        self.config = config
        self.extractor = extractor
        self.embedder = embedder
        self.extraction_cache = extraction_cache

    @staticmethod
    def _augment_entities(document: Document, entities: List[ExtractedEntity]) -> List[ExtractedEntity]:
        augmented = list(entities)
        title_norm = normalize_text(document.title)
        if title_norm and not is_low_signal_title(document.title):
            title_present = any(entity.normalized == title_norm for entity in augmented)
            if not title_present:
                augmented.insert(
                    0,
                    ExtractedEntity(
                        surface=document.title.strip(),
                        normalized=title_norm,
                        kind="title",
                        score=2.0,
                        metadata={"source": "document_title"},
                    ),
                )
        return augmented

    def annotate_documents(self, documents: Iterable[Document]) -> List[Document]:
        docs = list(documents)
        annotated: List[Document | None] = [None] * len(docs)
        uncached: List[tuple[int, Document, str]] = []

        for idx, document in enumerate(docs):
            text = document.combined_text()
            cache_payload = None
            if self.extraction_cache is not None:
                cache_payload = self.extraction_cache.get(
                    item_type="document",
                    item_id=document.doc_id,
                    text=text,
                    backend_name=self.extractor.name,
                )
            if cache_payload is not None:
                entities = [ExtractedEntity(**payload) for payload in cache_payload.get("items", [])]
                annotated[idx] = replace(document, entities=self._augment_entities(document, entities))
                continue
            uncached.append((idx, document, text))

        workers_fn = getattr(self.extractor, "document_parallelism", None)
        parallelism = int(workers_fn()) if callable(workers_fn) else 1

        def persist_entities(document: Document, text: str, entities: List[ExtractedEntity]) -> None:
            if self.extraction_cache is None:
                return
            self.extraction_cache.put(
                item_type="document",
                item_id=document.doc_id,
                text=text,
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
                        for entity in entities
                    ]
                },
            )

        if parallelism > 1 and len(uncached) > 1:
            with ThreadPoolExecutor(max_workers=parallelism) as executor:
                future_map = {
                    executor.submit(self.extractor.extract_document, document): (idx, document, text)
                    for idx, document, text in uncached
                }
                for future in as_completed(future_map):
                    idx, document, text = future_map[future]
                    entities = future.result()
                    persist_entities(document=document, text=text, entities=entities)
                    annotated[idx] = replace(document, entities=self._augment_entities(document, entities))
        else:
            for idx, document, text in uncached:
                entities = self.extractor.extract_document(document)
                persist_entities(document=document, text=text, entities=entities)
                annotated[idx] = replace(document, entities=self._augment_entities(document, entities))

        return [doc for doc in annotated if doc is not None]

    def build(self, documents: Iterable[Document]) -> DocumentGraphStore:
        annotated_docs = self.annotate_documents(documents)
        graph = nx.Graph()

        documents_by_id: Dict[str, Document] = {}
        entity_to_docs: Dict[str, List[str]] = defaultdict(list)
        entity_surface: Dict[str, str] = {}
        entity_kind: Dict[str, str] = {}
        doc_entity_terms: Dict[str, List[str]] = {}
        doc_term_freqs: Dict[str, Dict[str, int]] = {}
        doc_lengths: Dict[str, int] = {}
        lexical_doc_freq_counter: Counter[str] = Counter()

        for document in annotated_docs:
            documents_by_id[document.doc_id] = document
            graph.add_node(
                doc_node_id(document.doc_id),
                node_type="doc",
                node_id=doc_node_id(document.doc_id),
                ref_id=document.doc_id,
                title=document.title,
                entity_count=len(document.entities),
            )
            lexical_terms = extract_lexical_terms(
                document.combined_text(),
                min_token_length=self.config.lexical_min_token_length,
            )
            term_freqs = Counter(lexical_terms)
            doc_term_freqs[document.doc_id] = dict(term_freqs)
            doc_lengths[document.doc_id] = int(sum(term_freqs.values()))
            lexical_doc_freq_counter.update(term_freqs.keys())
            unique_entities: Dict[str, ExtractedEntity] = {}
            for entity in document.entities:
                entity_surface.setdefault(entity.normalized, entity.surface)
                entity_kind.setdefault(entity.normalized, entity.kind)
                previous = unique_entities.get(entity.normalized)
                if previous is None or float(entity.score) > float(previous.score):
                    unique_entities[entity.normalized] = entity
            doc_entity_terms[document.doc_id] = sorted(unique_entities.keys())
            for entity_term in sorted(unique_entities.keys()):
                entity_to_docs[entity_term].append(document.doc_id)

        num_docs = max(len(documents_by_id), 1)
        entity_doc_freq = {term: len(set(doc_ids)) for term, doc_ids in entity_to_docs.items()}
        entity_idf = {
            term: math.log((1.0 + num_docs) / (1.0 + freq)) + 1.0
            for term, freq in entity_doc_freq.items()
        }
        filtered_entity_nodes: Dict[str, EntityNode] = {}
        filtered_entity_to_doc_ids: Dict[str, List[str]] = {}

        for entity_term, doc_ids in entity_to_docs.items():
            unique_doc_ids = sorted(set(doc_ids))
            df = len(unique_doc_ids)
            if df < 1 or df > self.config.max_entity_doc_frequency:
                continue

            edge_weight = entity_idf[entity_term]
            if df > self.config.hub_entity_soft_limit:
                edge_weight = max(
                    0.0,
                    edge_weight - self.config.hub_entity_penalty * float(df - self.config.hub_entity_soft_limit),
                )
            if edge_weight < self.config.min_edge_weight:
                continue

            entity_key = entity_term
            entity_node = EntityNode(
                entity_id=entity_key,
                normalized=entity_term,
                surface=entity_surface.get(entity_term, entity_term),
                kind=entity_kind.get(entity_term, "entity"),
                doc_freq=df,
                idf=float(entity_idf[entity_term]),
            )
            filtered_entity_nodes[entity_key] = entity_node
            filtered_entity_to_doc_ids[entity_key] = unique_doc_ids
            graph.add_node(
                entity_node_id(entity_key),
                node_type="entity",
                node_id=entity_node_id(entity_key),
                ref_id=entity_key,
                surface=entity_node.surface,
                normalized=entity_node.normalized,
                kind=entity_node.kind,
                doc_freq=entity_node.doc_freq,
                idf=entity_node.idf,
            )
            for doc_id in unique_doc_ids:
                graph.add_edge(
                    doc_node_id(doc_id),
                    entity_node_id(entity_key),
                    weight=edge_weight,
                    shared_entities=[entity_node.surface],
                    components={
                        "entity_idf": float(entity_idf[entity_term]),
                        "doc_freq": float(df),
                    },
                )

        doc_vectors = self.embedder.embed_texts([doc.combined_text() for doc in annotated_docs])
        doc_embeddings = {
            doc.doc_id: doc_vectors[idx]
            for idx, doc in enumerate(annotated_docs)
        }
        lexical_avg_doc_length = (
            float(sum(doc_lengths.values())) / float(max(len(doc_lengths), 1))
            if doc_lengths
            else 0.0
        )

        from brie_rag.utils.text import classify_document_type
        document_types = {
            doc.doc_id: classify_document_type(doc.title, doc.text[:500])
            for doc in annotated_docs
        }

        return DocumentGraphStore(
            documents=documents_by_id,
            graph=graph,
            doc_embeddings=doc_embeddings,
            entity_nodes=filtered_entity_nodes,
            entity_doc_freq=entity_doc_freq,
            entity_idf=entity_idf,
            doc_entity_terms=doc_entity_terms,
            entity_to_doc_ids=filtered_entity_to_doc_ids,
            lexical_doc_freq=dict(lexical_doc_freq_counter),
            doc_term_freqs=doc_term_freqs,
            doc_lengths=doc_lengths,
            lexical_avg_doc_length=lexical_avg_doc_length,
            document_types=document_types,
        )
