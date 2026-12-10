from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from brie_rag.backends import HashingTextEmbedder, HeuristicEntityExtractor
from brie_rag.backends.interfaces import EntityExtractor, TextEmbedder
from brie_rag.config import ProjectConfig
from brie_rag.indexing.cache import EntityExtractionCache
from brie_rag.indexing.corpus import load_corpus_jsonl
from brie_rag.indexing.graph_builder import DocumentGraphBuilder
from brie_rag.indexing.query_subgraph import QuerySubgraphBuilder
from brie_rag.indexing.serialization import load_graph_store, save_graph_store
from brie_rag.retrieval.beam_search import BeamPathRetriever
from brie_rag.retrieval.doc_ranker import RecallFirstDocRanker
from brie_rag.schemas import Document, DocumentGraphStore, QuerySubgraph, RankedDocument, RetrievedPath


class DocumentGraphPipeline:
    """Build and query a relation-free entity-document graph."""

    def __init__(
        self,
        config: ProjectConfig,
        extractor: EntityExtractor,
        embedder: TextEmbedder,
        extraction_cache: EntityExtractionCache | None = None,
        query_extractor: EntityExtractor | None = None,
        query_extraction_cache: EntityExtractionCache | None = None,
        retriever: Any | None = None,
    ) -> None:
        self.config = config
        self.extractor = extractor
        self.embedder = embedder
        self.query_extractor = query_extractor or extractor
        self.graph_builder = DocumentGraphBuilder(
            config.graph,
            extractor,
            embedder,
            extraction_cache=extraction_cache,
        )
        self.query_builder = QuerySubgraphBuilder(
            config.retrieval,
            self.query_extractor,
            embedder,
            extraction_cache=query_extraction_cache or extraction_cache,
        )
        self.retriever = retriever or BeamPathRetriever(config.retrieval)
        self.doc_ranker = RecallFirstDocRanker(config.retrieval)
        self.graph_store: DocumentGraphStore | None = None

    @classmethod
    def from_defaults(cls, config: ProjectConfig | None = None) -> "DocumentGraphPipeline":
        cfg = config or ProjectConfig()
        policy_retriever = None
        if cfg.retrieval.use_policy_scorer:
            if not cfg.retrieval.policy_model_path:
                raise ValueError(
                    "retrieval.policy_model_path is required when use_policy_scorer=true"
                )
            if not cfg.retrieval.policy_embedding_path:
                raise ValueError(
                    "retrieval.policy_embedding_path is required when use_policy_scorer=true"
                )
            if cfg.retrieval.policy_action_mode != "entity_doc_pair":
                raise ValueError("The exported policy supports policy_action_mode='entity_doc_pair'")
            try:
                from brie_rag.policy.scorer import PairActionPolicyScorer
                from brie_rag.retrieval.policy_beam_search import PolicyBeamPathRetriever
            except ModuleNotFoundError as exc:
                if exc.name == "torch":
                    raise ModuleNotFoundError(
                        "Learned policy retrieval requires PyTorch. Install brie-rag[policy]."
                    ) from exc
                raise
            policy_scorer = PairActionPolicyScorer(
                checkpoint_path=cfg.retrieval.policy_model_path,
                embedding_path=cfg.retrieval.policy_embedding_path,
                device=cfg.retrieval.policy_device,
                embedding_bank_device=cfg.retrieval.policy_embedding_bank_device,
                trust_legacy=cfg.retrieval.policy_trust_legacy,
            )
            policy_retriever = PolicyBeamPathRetriever(
                cfg.retrieval,
                policy_scorer=policy_scorer,
                policy_weight=cfg.retrieval.policy_weight,
            )
        if cfg.extractor.backend == "heuristic":
            extractor = HeuristicEntityExtractor(
                min_token_length=cfg.graph.min_token_length,
                max_entities=cfg.graph.max_entities_per_doc,
            )
        elif cfg.extractor.backend in {"llm", "openai-compatible"}:
            from brie_rag.backends.openai_compatible import OpenAICompatibleEntityExtractor
            from brie_rag.services import load_llm_service

            extractor = OpenAICompatibleEntityExtractor(
                service=load_llm_service(
                    defaults={
                        "base_url": cfg.extractor.llm_api_base_url,
                        "model": cfg.extractor.llm_model,
                    }
                ),
                max_document_entities=cfg.extractor.llm_max_document_items,
                max_query_entities=cfg.extractor.llm_max_query_items,
                max_input_chars=cfg.extractor.llm_max_input_chars,
                timeout_sec=cfg.extractor.llm_timeout_sec,
                max_retries=cfg.extractor.llm_max_retries,
                temperature=cfg.extractor.llm_temperature,
                parallel_workers=cfg.extractor.llm_parallel_workers,
                allow_heuristic_fallback=cfg.extractor.llm_allow_heuristic_fallback,
            )
        else:
            raise ValueError(f"Unsupported extractor backend: {cfg.extractor.backend}")

        if cfg.embedder.backend == "hashing":
            embedder = HashingTextEmbedder()
        elif cfg.embedder.backend in {"api", "openai-compatible"}:
            from brie_rag.backends.openai_compatible import OpenAICompatibleTextEmbedder
            from brie_rag.services import load_embedding_service

            embedder = OpenAICompatibleTextEmbedder(
                service=load_embedding_service(
                    defaults={
                        "base_url": cfg.embedder.api_base_url,
                        "model": cfg.embedder.api_model_name,
                    }
                ),
                batch_size=cfg.embedder.batch_size,
                timeout_sec=cfg.embedder.timeout_sec,
                max_retries=cfg.embedder.max_retries,
                retry_backoff=cfg.embedder.retry_backoff,
            )
        else:
            raise ValueError(f"Unsupported embedder backend: {cfg.embedder.backend}")
        extraction_cache = (
            EntityExtractionCache(cfg.extractor.cache_db_path)
            if cfg.extractor.cache_db_path
            else None
        )
        query_extractor = None
        query_cache = None
        if cfg.query_extractor is not None:
            if cfg.query_extractor.backend == "heuristic":
                query_extractor = HeuristicEntityExtractor(
                    min_token_length=cfg.graph.min_token_length,
                    max_entities=cfg.graph.max_entities_per_doc,
                )
            elif cfg.query_extractor.backend in {"llm", "openai-compatible"}:
                from brie_rag.backends.openai_compatible import OpenAICompatibleEntityExtractor
                from brie_rag.services import load_llm_service

                query_extractor = OpenAICompatibleEntityExtractor(
                    service=load_llm_service(
                        defaults={
                            "base_url": cfg.query_extractor.llm_api_base_url,
                            "model": cfg.query_extractor.llm_model,
                        }
                    ),
                    max_document_entities=cfg.query_extractor.llm_max_document_items,
                    max_query_entities=cfg.query_extractor.llm_max_query_items,
                    max_input_chars=cfg.query_extractor.llm_max_input_chars,
                    timeout_sec=cfg.query_extractor.llm_timeout_sec,
                    max_retries=cfg.query_extractor.llm_max_retries,
                    temperature=cfg.query_extractor.llm_temperature,
                    parallel_workers=cfg.query_extractor.llm_parallel_workers,
                    allow_heuristic_fallback=cfg.query_extractor.llm_allow_heuristic_fallback,
                )
            else:
                raise ValueError(
                    f"Unsupported query extractor backend: {cfg.query_extractor.backend}"
                )
            query_cache = (
                EntityExtractionCache(cfg.query_extractor.cache_db_path)
                if cfg.query_extractor.cache_db_path
                else None
            )

        return cls(
            config=cfg,
            extractor=extractor,
            embedder=embedder,
            extraction_cache=extraction_cache,
            query_extractor=query_extractor,
            query_extraction_cache=query_cache,
            retriever=policy_retriever,
        )

    def _require_graph(self) -> DocumentGraphStore:
        if self.graph_store is None:
            raise RuntimeError("Build or load a graph before retrieval.")
        return self.graph_store

    def build_graph(self, documents: Iterable[Document]) -> DocumentGraphStore:
        self.graph_store = self.graph_builder.build(documents)
        return self.graph_store

    def build_graph_from_corpus(self, corpus_path: str | Path) -> DocumentGraphStore:
        return self.build_graph(load_corpus_jsonl(corpus_path))

    def save_graph(self, path: str | Path) -> None:
        save_graph_store(path, self._require_graph())

    def load_graph(self, path: str | Path) -> DocumentGraphStore:
        self.graph_store = load_graph_store(path)
        return self.graph_store

    def build_query_subgraph(self, query_id: str, query_text: str) -> QuerySubgraph:
        return self.query_builder.build(query_id, query_text, self._require_graph())

    def retrieve_paths(self, query_id: str, query_text: str) -> list[RetrievedPath]:
        subgraph = self.build_query_subgraph(query_id, query_text)
        return self.retriever.retrieve(subgraph, self._require_graph())

    def retrieve_documents_from_subgraph(
        self,
        subgraph: QuerySubgraph,
        top_k: int | None = None,
    ) -> list[RankedDocument]:
        store = self._require_graph()
        final_k = int(top_k or self.config.retrieval.top_docs)
        paths = self.retriever.retrieve(subgraph, store)
        return self.doc_ranker.rank(
            seed_scores=subgraph.seed_scores,
            paths=paths,
            store=store,
            subgraph=subgraph,
            top_k=final_k,
        )[:final_k]

    def retrieve_documents(
        self,
        query_id: str,
        query_text: str,
        top_k: int | None = None,
    ) -> list[RankedDocument]:
        subgraph = self.build_query_subgraph(query_id, query_text)
        return self.retrieve_documents_from_subgraph(subgraph, top_k=top_k)

    def close(self) -> None:
        caches = (
            self.graph_builder.extraction_cache,
            self.query_builder.extraction_cache,
        )
        closed_ids: set[int] = set()
        for cache in caches:
            if cache is not None and id(cache) not in closed_ids:
                cache.close()
                closed_ids.add(id(cache))

    def __enter__(self) -> "DocumentGraphPipeline":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
