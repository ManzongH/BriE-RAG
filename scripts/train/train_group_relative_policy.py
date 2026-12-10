from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import torch

from brie_rag.config import ProjectConfig
from brie_rag.data import load_questions
from brie_rag.evaluation.recall import resolve_gold_doc_ids
from brie_rag.pipeline import DocumentGraphPipeline
from brie_rag.training.group_relative import (
    GroupRelativeConfig,
    GroupRelativePolicyTrainer,
    seed_everything,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Refine a BriE pair-action checkpoint with group-relative policy gradients"
    )
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--embedding-bank", required=True)
    parser.add_argument("--graph", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config")
    parser.add_argument("--dataset-name", default="")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--adaptive-min-group-size", type=int, default=2)
    parser.add_argument("--disable-adaptive-group-size", action="store_true")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--reward-mode",
        default="rank_path_v1",
        choices=[
            "rank_path_v1",
            "support_completion_v1",
            "support_completion_rank_path_v1",
            "full_support_rank_v1",
            "missing_gold_recovery_v1",
            "rank_v1",
            "path_v1",
        ],
    )
    parser.add_argument("--target-k", type=int, default=10)
    parser.add_argument("--reward-top-k", type=int, default=10)
    parser.add_argument("--full-recall-weight", type=float, default=0.5)
    parser.add_argument("--rank-weight", type=float, default=0.5)
    parser.add_argument("--path-weight", type=float, default=0.5)
    parser.add_argument("--min-reward-diff", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--sample-timeout-seconds", type=float, default=0.0)
    parser.add_argument("--checkpoint-interval", type=int, default=50)
    parser.add_argument("--device")
    parser.add_argument("--embedding-bank-device")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--validation-questions")
    parser.add_argument("--validation-dataset-name", default="heldout")
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--validation-top-k", type=int, default=10)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0005)
    return parser


def _portable_checkpoint_config(
    source_config: dict,
    embedding_bank: Path,
    checkpoint_path: Path,
) -> dict:
    allowed_fields = {
        "embedding_dim",
        "hidden_dim",
        "num_heads",
        "action_doc_scale",
        "action_doc_text_char_limit",
    }
    config = {
        key: source_config[key]
        for key in allowed_fields
        if key in source_config
    }
    config["embedding_path"] = os.path.relpath(
        embedding_bank.resolve(), checkpoint_path.resolve().parent
    )
    config.pop("precomputed_path", None)
    return config


def _validation_fr_at_k(
    pipeline: DocumentGraphPipeline,
    questions: list[dict],
    dataset_name: str,
    top_k: int,
) -> tuple[float, int]:
    if pipeline.graph_store is None:
        raise RuntimeError("Load a graph before validation")
    store = pipeline.graph_store
    retriever = pipeline.retriever
    original_temperature = getattr(retriever, "temperature", 0.0)
    policy_model = getattr(getattr(retriever, "policy_scorer", None), "model", None)
    original_training_mode = (
        bool(policy_model.training) if policy_model is not None else None
    )
    retriever.temperature = 0.0
    if policy_model is not None:
        policy_model.eval()
    full_recall_sum = 0.0
    evaluated = 0
    try:
        for question in questions:
            gold_doc_ids = [
                str(doc_id)
                for doc_id in (
                    question.get("gold_doc_ids")
                    or resolve_gold_doc_ids(question, store)
                )
                if str(doc_id)
            ]
            if not gold_doc_ids:
                continue
            question_id = str(question.get("id", "question"))
            ranked = pipeline.retrieve_documents(
                f"{dataset_name}-{question_id}",
                str(question.get("question", "")),
                top_k=top_k,
            )
            predicted = {item.doc_id for item in ranked[:top_k]}
            full_recall_sum += float(set(gold_doc_ids).issubset(predicted))
            evaluated += 1
    finally:
        retriever.temperature = original_temperature
        if policy_model is not None:
            policy_model.train(original_training_mode)
    if evaluated == 0:
        raise ValueError("validation questions contain no resolvable gold documents")
    return full_recall_sum / float(evaluated), evaluated


def main() -> None:
    args = build_parser().parse_args()
    if args.epochs <= 0:
        raise ValueError("epochs must be positive")
    if args.validation_top_k <= 0:
        raise ValueError("validation_top_k must be positive")
    if args.early_stopping_patience < 0:
        raise ValueError("early_stopping_patience cannot be negative")
    if args.early_stopping_min_delta < 0.0:
        raise ValueError("early_stopping_min_delta cannot be negative")
    seed_everything(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = ProjectConfig.from_json(args.config) if args.config else ProjectConfig()
    cfg.runtime.output_dir = str(output_dir)
    cfg.runtime.cache_dir = str(output_dir / "cache")
    if cfg.extractor.cache_db_path:
        cfg.extractor.cache_db_path = str(output_dir / "cache" / "entity_extractions.sqlite")
    if cfg.query_extractor is not None and cfg.query_extractor.cache_db_path:
        cfg.query_extractor.cache_db_path = str(
            output_dir / "cache" / "query_entity_extractions.sqlite"
        )
    cfg.retrieval.use_policy_scorer = True
    cfg.retrieval.policy_action_mode = "entity_doc_pair"
    cfg.retrieval.policy_model_path = str(args.base_checkpoint)
    cfg.retrieval.policy_embedding_path = str(args.embedding_bank)
    cfg.retrieval.policy_weight = 1.0
    cfg.retrieval.policy_device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg.retrieval.policy_embedding_bank_device = args.embedding_bank_device
    pipeline = DocumentGraphPipeline.from_defaults(cfg)
    pipeline.load_graph(args.graph)
    questions = load_questions(args.questions)
    if args.limit is not None:
        questions = questions[: args.limit]
    validation_questions = (
        load_questions(args.validation_questions)
        if args.validation_questions
        else []
    )
    if args.validation_limit is not None:
        validation_questions = validation_questions[: args.validation_limit]

    group_config = GroupRelativeConfig(
        learning_rate=args.learning_rate,
        group_size=args.group_size,
        temperature=args.temperature,
        reward_mode=args.reward_mode,
        target_k=args.target_k,
        reward_top_k=args.reward_top_k,
        full_recall_weight=args.full_recall_weight,
        rank_weight=args.rank_weight,
        path_weight=args.path_weight,
        min_reward_diff=args.min_reward_diff,
        max_grad_norm=args.max_grad_norm,
        sample_timeout_seconds=args.sample_timeout_seconds,
        seed=args.seed,
        adaptive_group_size=not args.disable_adaptive_group_size,
        min_group_size=args.adaptive_min_group_size,
    )
    scorer = pipeline.retriever.policy_scorer
    model = scorer.model
    optimizer = torch.optim.AdamW(model.parameters(), lr=group_config.learning_rate)
    history = []

    trainer: GroupRelativePolicyTrainer

    def checkpoint_callback(record: dict) -> None:
        if trainer.global_step % max(1, int(args.checkpoint_interval)) != 0:
            return
        checkpoint_path = output_dir / f"checkpoint_step_{trainer.global_step:06d}.pt"
        trainer.save_checkpoint(
            checkpoint_path,
            metadata={"latest_update": record},
            checkpoint_config=_portable_checkpoint_config(
                scorer.checkpoint_config,
                Path(args.embedding_bank),
                checkpoint_path,
            ),
        )

    trainer = GroupRelativePolicyTrainer(
        model=model,
        optimizer=optimizer,
        config=group_config,
        pipeline=pipeline,
        checkpoint_callback=checkpoint_callback,
        checkpoint_config=scorer.checkpoint_config,
    )
    run_config = {
        "base_checkpoint": str(args.base_checkpoint),
        "embedding_bank": str(args.embedding_bank),
        "graph": str(args.graph),
        "questions": str(args.questions),
        "dataset_name": args.dataset_name,
        "epochs": args.epochs,
        "question_count": len(questions),
        "validation_questions": str(args.validation_questions or ""),
        "validation_question_count": len(validation_questions),
        "validation_dataset_name": args.validation_dataset_name,
        "validation_top_k": args.validation_top_k,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.early_stopping_min_delta,
        "group_relative_config": asdict(group_config),
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    validation_history = []
    best_validation_fr = None
    best_epoch = None
    best_model_state = None
    non_improving_epochs = 0
    stopped_early = False
    completed_epochs = 0
    best_checkpoint = output_dir / "best_validation_checkpoint.pt"

    for epoch in range(1, args.epochs + 1):
        completed_epochs = epoch
        for question in questions:
            result = trainer.train_question(question, dataset_name=args.dataset_name)
            history.append(
                {
                    "epoch": epoch,
                    "question_id": str(question.get("id", "")),
                    **asdict(result),
                }
            )
        if not validation_questions:
            continue
        validation_fr, evaluated = _validation_fr_at_k(
            pipeline=pipeline,
            questions=validation_questions,
            dataset_name=args.validation_dataset_name,
            top_k=args.validation_top_k,
        )
        improved = (
            best_validation_fr is None
            or validation_fr > best_validation_fr + args.early_stopping_min_delta
        )
        validation_history.append(
            {
                "epoch": epoch,
                "fr_at_k": validation_fr,
                "top_k": args.validation_top_k,
                "evaluated": evaluated,
                "improved": improved,
            }
        )
        if improved:
            best_validation_fr = validation_fr
            best_epoch = epoch
            non_improving_epochs = 0
            best_model_state = copy.deepcopy(model.state_dict())
            trainer.save_checkpoint(
                best_checkpoint,
                metadata={
                    "epoch": epoch,
                    "validation_fr_at_k": validation_fr,
                    "validation_top_k": args.validation_top_k,
                },
                checkpoint_config=_portable_checkpoint_config(
                    scorer.checkpoint_config,
                    Path(args.embedding_bank),
                    best_checkpoint,
                ),
            )
        else:
            non_improving_epochs += 1
            if (
                args.early_stopping_patience > 0
                and non_improving_epochs >= args.early_stopping_patience
            ):
                stopped_early = True
                break
    history_path = output_dir / "history.json"
    history_path.write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if validation_history:
        (output_dir / "validation_history.json").write_text(
            json.dumps(validation_history, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    final_checkpoint = output_dir / "final_checkpoint.pt"
    trainer.save_checkpoint(
        final_checkpoint,
        metadata={
            "requested_epochs": args.epochs,
            "completed_epochs": completed_epochs,
            "history_file": history_path.name,
            "best_validation_epoch": best_epoch,
            "best_validation_fr_at_k": best_validation_fr,
        },
        checkpoint_config=_portable_checkpoint_config(
            scorer.checkpoint_config,
            Path(args.embedding_bank),
            final_checkpoint,
        ),
    )
    report = {
        "questions": len(questions),
        "updates": sum(1 for item in history if item["updated"]),
        "skips": sum(1 for item in history if not item["updated"]),
        "global_step": trainer.global_step,
        "final_checkpoint": str(final_checkpoint),
        "completed_epochs": completed_epochs,
        "stopped_early": stopped_early,
        "best_validation_epoch": best_epoch,
        "best_validation_fr_at_k": best_validation_fr,
    }
    (output_dir / "final_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
