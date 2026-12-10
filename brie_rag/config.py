from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict


@dataclass
class DataConfig:
    dataset_root: str = "./dataset"
    train_dataset: str = "batch_1"
    val_dataset: str = "wiki"


@dataclass
class GraphBuildConfig:
    min_token_length: int = 3
    lexical_min_token_length: int = 2
    max_entities_per_doc: int = 64
    max_entity_doc_frequency: int = 256
    hub_entity_soft_limit: int = 32
    hub_entity_penalty: float = 0.15
    min_edge_weight: float = 0.5
    max_shared_entities_per_edge: int = 12


@dataclass
class RetrievalConfig:
    seed_candidate_mode: str = "hybrid"
    seed_top_k: int = 24
    dense_seed_top_k: int = 20
    sparse_seed_top_k: int = 24
    entity_seed_top_k: int = 20
    seed_dense_weight: float = 0.2
    seed_sparse_weight: float = 0.5
    seed_entity_weight: float = 0.3
    seed_rule_doc_pool_top_k: int = 0
    seed_candidate_pool_only: bool = False
    seed_symbolic_merge: bool = False
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    expansion_hops: int = 3
    max_neighbors_per_hop: int = 16
    beam_size: int = 12
    max_path_length: int = 5
    max_branching_factor: int = 10
    novelty_bonus: float = 0.1
    top_paths: int = 20
    top_docs: int = 30
    max_bridge_entities_per_hop: int = 5
    doc_final_seed_weight: float = 1.0
    doc_path_score_weight: float = 1.0
    doc_evidence_hits_weight: float = 0.0
    doc_coverage_aware_enabled: bool = False
    doc_coverage_new_cluster_weight: float = 0.0
    doc_coverage_seen_cluster_penalty: float = 0.0
    anchor_neighbors_per_doc: int = 32
    anchor_neighbor_seed_weight: float = 0.5
    anchor_neighbor_title_bonus: float = 8.0
    preserve_base_top_k: int = 20
    anchor_person_bonus: float = 10.0
    anchor_text_seed_top_k: int = 12
    anchor_text_match_weight: float = 3.0
    anchor_text_char_limit: int = 1200
    anchor_text_exact_only: bool = False
    collapse_duplicate_titles: bool = True
    max_docs_per_varied_title: int = 5
    use_type_aware: bool = True
    use_bridge: bool = True
    policy_action_mode: str = "entity_doc_pair"
    action_doc_scale: float = 0.3
    max_docs_per_entity_action: int = 5
    max_pair_actions_per_state: int = 64
    action_doc_text_char_limit: int = 800
    path_diversity_enabled: bool = False
    path_diversity_lambda: float = 0.0
    path_diversity_beta_doc: float = 0.0
    path_diversity_gamma_entity: float = 0.0
    path_diversity_delta_seed: float = 0.0
    path_diversity_candidate_pool_factor: int = 3
    path_diversity_new_doc_quota: int = 0
    path_embedding_mmr_enabled: bool = False
    path_embedding_mmr_lambda: float = 0.7
    path_embedding_mmr_candidate_pool_factor: int = 3
    path_embedding_mmr_doc_scope: str = "all"
    # Multi-round bridge diffusion parameters
    bridge_rounds: int = 1  # Number of bridge diffusion rounds (1 = single round)
    bridge_round_top_k: int = 5  # Top-k bridge entities per round
    bridge_round_weight_decay: float = 0.5  # Weight decay for each round
    bridge_round_confidence_threshold: float = 0.3  # Min confidence to propagate to next round
    # Iterative retrieval parameters
    iterative_rounds: int = 1  # Number of retrieval rounds (1 = no iteration)
    iterative_round_weight_decay: float = 0.5  # Weight decay for each round (round_n_weight = decay^n)
    # Query decomposition parameters
    use_query_decomposition: bool = False  # Enable query decomposition for multi-hop questions
    decomposition_merge_weight: float = 0.3  # Weight for decomposed retrieval vs original (0=only decomp, 1=only original)
    # Learned bridge selection is opt-in because model artifacts are not bundled.
    use_policy_scorer: bool = False
    policy_model_path: str | None = None
    policy_embedding_path: str | None = None
    policy_trust_legacy: bool = False
    policy_device: str | None = None  # Optional policy device override, e.g. "cpu" for eval while training on GPU
    policy_embedding_bank_device: str | None = None  # Keep precomputed embedding bank on cpu to reduce GPU memory.
    policy_use_history: bool = True  # Disable for no-history bridge-policy ablations.
    policy_history_mode: str = "normal"  # normal, none, or shuffle for history diagnostics.
    policy_history_shuffle_seed: int = 13
    policy_coverage_state_enabled: bool = False
    policy_coverage_state_mode: str = "full_state"  # full_state, no_state, random_state, or stale_state.
    policy_coverage_new_doc_bonus: float = 0.5
    policy_coverage_semantic_novelty_weight: float = 0.5
    policy_coverage_visited_doc_penalty: float = 1.0
    policy_coverage_seen_entity_penalty: float = 0.5
    policy_coverage_new_entity_weight: float = 0.1
    policy_coverage_new_seed_cluster_weight: float = 0.3
    policy_coverage_seed_score_weight: float = 0.0
    policy_coverage_random_seed: int = 13
    policy_weight: float = 1.0  # V4 main method uses pure policy for doc->entity bridge selection


@dataclass
class TrainingConfig:
    learning_rate: float = 1e-5
    sft_bce_weight: float = 1.0
    group_size: int = 4
    reward_top_k: int = 10
    full_recall_weight: float = 0.5
    rank_weight: float = 0.5
    path_weight: float = 0.5
    max_grad_norm: float = 1.0


@dataclass
class RuntimeConfig:
    project_name: str = "BriE-RAG"
    cache_dir: str = "./artifacts/cache"
    output_dir: str = "./artifacts/output"
    verbose: bool = True


@dataclass
class EmbedderConfig:
    backend: str = "hashing"
    api_model_name: str = ""
    api_base_url: str = ""
    cache_db_path: str = "./artifacts/cache/embeddings.sqlite"
    batch_size: int = 64
    timeout_sec: int = 60
    max_retries: int = 5
    retry_backoff: float = 1.5


@dataclass
class ExtractorConfig:
    backend: str = "heuristic"
    cache_db_path: str = "./artifacts/cache/entity_extractions.sqlite"
    llm_model: str = ""
    llm_api_base_url: str = ""
    llm_timeout_sec: int = 90
    llm_max_retries: int = 3
    llm_temperature: float = 0.0
    llm_max_input_chars: int = 6000
    llm_max_document_items: int = 24
    llm_max_query_items: int = 8
    llm_parallel_workers: int = 16
    llm_skip_failed_documents: bool = True
    llm_allow_heuristic_fallback: bool = True


@dataclass
class ReaderConfig:
    llm_model: str = ""
    llm_api_base_url: str = ""
    temperature: float = 0.0
    timeout_sec: int = 120
    max_retries: int = 5
    retry_backoff: float = 1.5
    max_workers: int = 48
    retrieval_workers: int = 8
    max_context_tokens: int = 5120
    retrieval_top_k: int = 30
    judge_with_llm: bool = True
    refine_long_answers: bool = False
    long_answer_token_threshold: int = 100
    output_tag: str = "qa"


@dataclass
class ProjectConfig:
    data: DataConfig = field(default_factory=DataConfig)
    graph: GraphBuildConfig = field(default_factory=GraphBuildConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    extractor: ExtractorConfig = field(default_factory=ExtractorConfig)
    reader: ReaderConfig = field(default_factory=ReaderConfig)
    query_extractor: ExtractorConfig | None = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _section_kwargs(section_cls: type, payload: Dict[str, Any]) -> Dict[str, Any]:
        known_fields = {item.name for item in fields(section_cls)}
        return {key: value for key, value in payload.items() if key in known_fields}

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ProjectConfig":
        query_extractor = None
        if "query_extractor" in payload and payload["query_extractor"] is not None:
            query_extractor = ExtractorConfig(**cls._section_kwargs(ExtractorConfig, payload["query_extractor"]))
        return cls(
            data=DataConfig(**cls._section_kwargs(DataConfig, payload.get("data", {}))),
            graph=GraphBuildConfig(**cls._section_kwargs(GraphBuildConfig, payload.get("graph", {}))),
            retrieval=RetrievalConfig(**cls._section_kwargs(RetrievalConfig, payload.get("retrieval", {}))),
            training=TrainingConfig(**cls._section_kwargs(TrainingConfig, payload.get("training", {}))),
            runtime=RuntimeConfig(**cls._section_kwargs(RuntimeConfig, payload.get("runtime", {}))),
            embedder=EmbedderConfig(**cls._section_kwargs(EmbedderConfig, payload.get("embedder", {}))),
            extractor=ExtractorConfig(**cls._section_kwargs(ExtractorConfig, payload.get("extractor", {}))),
            reader=ReaderConfig(**cls._section_kwargs(ReaderConfig, payload.get("reader", {}))),
            query_extractor=query_extractor,
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "ProjectConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)
