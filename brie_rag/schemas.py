from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List

import networkx as nx
import numpy as np


class DocType(Enum):
    PERSON = "person"
    LOCATION = "location"
    ORGANIZATION = "organization"
    CREATIVE_WORK = "creative_work"
    EVENT = "event"
    GENERIC = "generic"


DOC_NODE_PREFIX = "doc::"
ENTITY_NODE_PREFIX = "entity::"


def doc_node_id(doc_id: str) -> str:
    return f"{DOC_NODE_PREFIX}{doc_id}"


def entity_node_id(entity_key: str) -> str:
    return f"{ENTITY_NODE_PREFIX}{entity_key}"


def is_doc_node(node_id: str) -> bool:
    return str(node_id).startswith(DOC_NODE_PREFIX)


def is_entity_node(node_id: str) -> bool:
    return str(node_id).startswith(ENTITY_NODE_PREFIX)


def strip_node_prefix(node_id: str) -> str:
    value = str(node_id)
    if value.startswith(DOC_NODE_PREFIX):
        return value[len(DOC_NODE_PREFIX):]
    if value.startswith(ENTITY_NODE_PREFIX):
        return value[len(ENTITY_NODE_PREFIX):]
    return value


@dataclass
class ExtractedEntity:
    surface: str
    normalized: str
    kind: str = "entity"
    score: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    entities: List[ExtractedEntity] = field(default_factory=list)

    def combined_text(self) -> str:
        if self.title and self.text:
            return f"{self.title}\n{self.text}"
        return self.title or self.text


@dataclass
class EdgeMetadata:
    weight: float
    shared_entities: List[str]
    components: Dict[str, float] = field(default_factory=dict)


@dataclass
class EntityNode:
    entity_id: str
    normalized: str
    surface: str
    kind: str = "entity"
    doc_freq: int = 0
    idf: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryState:
    query_id: str
    text: str
    entities: List[ExtractedEntity]
    embedding: np.ndarray


@dataclass
class QuerySubgraph:
    query: QueryState
    graph: nx.Graph
    seed_node_ids: List[str]
    seed_doc_ids: List[str]
    seed_entity_ids: List[str]
    candidate_doc_ids: List[str]
    candidate_entity_ids: List[str]
    seed_scores: Dict[str, float]
    entity_seed_scores: Dict[str, float]
    anchor_doc_ids: List[str] = field(default_factory=list)
    target_types: List[DocType] = field(default_factory=list)


@dataclass
class RetrievedPath:
    node_ids: List[str]
    doc_ids: List[str]
    score: float
    bridge_entities: List[List[str]] = field(default_factory=list)
    transition_scores: List[float] = field(default_factory=list)


@dataclass
class RankedDocument:
    doc_id: str
    score: float
    features: Dict[str, float] = field(default_factory=dict)


@dataclass
class DocumentGraphStore:
    documents: Dict[str, Document]
    graph: nx.Graph
    doc_embeddings: Dict[str, np.ndarray]
    entity_nodes: Dict[str, EntityNode]
    entity_doc_freq: Dict[str, int]
    entity_idf: Dict[str, float]
    doc_entity_terms: Dict[str, List[str]] = field(default_factory=dict)
    entity_to_doc_ids: Dict[str, List[str]] = field(default_factory=dict)
    lexical_doc_freq: Dict[str, int] = field(default_factory=dict)
    doc_term_freqs: Dict[str, Dict[str, int]] = field(default_factory=dict)
    doc_lengths: Dict[str, int] = field(default_factory=dict)
    lexical_avg_doc_length: float = 0.0
    document_types: Dict[str, DocType] = field(default_factory=dict)

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.entity_nodes = dict(getattr(self, "entity_nodes", {}) or {})
        self.doc_entity_terms = dict(getattr(self, "doc_entity_terms", {}) or {})
        self.entity_to_doc_ids = dict(getattr(self, "entity_to_doc_ids", {}) or {})
        self.lexical_doc_freq = dict(getattr(self, "lexical_doc_freq", {}) or {})
        self.doc_term_freqs = dict(getattr(self, "doc_term_freqs", {}) or {})
        self.doc_lengths = dict(getattr(self, "doc_lengths", {}) or {})
        self.lexical_avg_doc_length = float(getattr(self, "lexical_avg_doc_length", 0.0) or 0.0)
        self.document_types = dict(getattr(self, "document_types", {}) or {})

    def ensure_document_types(self) -> None:
        """Lazily compute document_types if not already populated."""
        if self.document_types:
            return
        from brie_rag.utils.text import classify_document_type
        self.document_types = {
            doc_id: classify_document_type(doc.title, doc.text[:500])
            for doc_id, doc in self.documents.items()
        }

    @staticmethod
    def doc_node_id(doc_id: str) -> str:
        return doc_node_id(doc_id)

    @staticmethod
    def entity_node_id(entity_key: str) -> str:
        return entity_node_id(entity_key)

    @staticmethod
    def node_type(node_id: str) -> str:
        if is_doc_node(node_id):
            return "doc"
        if is_entity_node(node_id):
            return "entity"
        return str(node_id).split(":", 1)[0]

    @staticmethod
    def unwrap_node_id(node_id: str) -> str:
        return strip_node_prefix(node_id)

    def neighbors(self, doc_id: str) -> List[str]:
        if doc_id not in self.graph:
            return []
        return list(self.graph.neighbors(doc_id))

    def edge_metadata(self, left: str, right: str) -> EdgeMetadata:
        data = self.graph[left][right]
        return EdgeMetadata(
            weight=float(data.get("weight", 0.0)),
            shared_entities=list(data.get("shared_entities", [])),
            components=dict(data.get("components", {})),
        )

    def summary(self) -> Dict[str, Any]:
        return {
            "num_documents": len(self.documents),
            "num_edges": int(self.graph.number_of_edges()),
            "num_entities": len(self.entity_nodes),
            "num_lexical_terms": len(self.lexical_doc_freq),
        }
