from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from brie_rag.config import ProjectConfig
from brie_rag.data import load_questions
from brie_rag.evaluation.recall import resolve_gold_doc_ids
from brie_rag.pipeline import DocumentGraphPipeline
from brie_rag.training.transition_data import (
    build_transition_data_from_question,
    save_transition_examples,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build pair-action transition supervision")
    parser.add_argument("--graph", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config")
    parser.add_argument("--dataset-name", default="")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-docs-per-entity", type=int, default=5)
    parser.add_argument("--max-actions", type=int, default=64)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = ProjectConfig.from_json(args.config) if args.config else ProjectConfig()
    pipeline = DocumentGraphPipeline.from_defaults(cfg)
    store = pipeline.load_graph(args.graph)
    questions = load_questions(args.questions)
    if args.limit is not None:
        questions = questions[: args.limit]

    examples = []
    for index, question in enumerate(questions):
        query_id = str(question.get("id", f"question-{index}"))
        subgraph = pipeline.build_query_subgraph(query_id, str(question["question"]))
        row = dict(question)
        row["gold_doc_ids"] = resolve_gold_doc_ids(row, store)
        examples.extend(
            build_transition_data_from_question(
                question=row,
                store=store,
                graph=subgraph.graph,
                seed_doc_ids=list(subgraph.seed_doc_ids),
                seed_scores=dict(subgraph.seed_scores),
                max_docs_per_entity=args.max_docs_per_entity,
                max_actions=args.max_actions,
                dataset_name=args.dataset_name,
            )
        )
    save_transition_examples(args.output, examples)
    print(
        json.dumps(
            {
                "questions": len(questions),
                "examples": len(examples),
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
