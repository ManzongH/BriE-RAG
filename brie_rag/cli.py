from __future__ import annotations

import argparse
import json
import math
from numbers import Integral, Real
from pathlib import Path
from typing import Any

from brie_rag.config import ProjectConfig
from brie_rag.data import load_questions
from brie_rag.evaluation import RecallEvaluator
from brie_rag.pipeline import DocumentGraphPipeline
from brie_rag.schemas import RankedDocument, RetrievedPath


DEFAULT_DEMO_CORPUS = "examples/corpus.jsonl"
DEFAULT_DEMO_QUERY = "Which engine did Ada Lovelace write notes about?"


def _load_config(path: str | None) -> ProjectConfig:
    return ProjectConfig.from_json(path) if path else ProjectConfig()


def _path_payload(path: RetrievedPath) -> dict:
    return {
        "doc_ids": path.doc_ids,
        "score": path.score,
        "bridge_entities": path.bridge_entities,
        "transition_scores": path.transition_scores,
    }


def _ranked_payload(item: RankedDocument) -> dict:
    return {"doc_id": item.doc_id, "score": item.score, "features": item.features}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _emit(payload: dict, output: str | Path | None = None) -> None:
    rendered = json.dumps(_json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False)
    if output is not None:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


def _cmd_demo(args: argparse.Namespace) -> None:
    cfg = _load_config(args.config)
    pipeline = DocumentGraphPipeline.from_defaults(cfg)
    store = pipeline.build_graph_from_corpus(args.corpus)
    paths = pipeline.retrieve_paths("demo-query", args.query)
    docs = pipeline.retrieve_documents("demo-query", args.query, top_k=args.top_k)
    _emit(
        {
            "graph_summary": store.summary(),
            "query": args.query,
            "num_paths": len(paths),
            "paths": [_path_payload(path) for path in paths],
            "top_docs": [_ranked_payload(item) for item in docs],
        },
        args.output,
    )


def _cmd_build(args: argparse.Namespace) -> None:
    pipeline = DocumentGraphPipeline.from_defaults(_load_config(args.config))
    store = pipeline.build_graph_from_corpus(args.corpus)
    pipeline.save_graph(args.output)
    _emit({"output": str(args.output), "graph_summary": store.summary()})


def _cmd_retrieve(args: argparse.Namespace) -> None:
    pipeline = DocumentGraphPipeline.from_defaults(_load_config(args.config))
    pipeline.load_graph(args.graph)
    paths = pipeline.retrieve_paths(args.query_id, args.query)
    docs = pipeline.retrieve_documents(args.query_id, args.query, top_k=args.top_k)
    _emit(
        {
            "query_id": args.query_id,
            "query": args.query,
            "paths": [_path_payload(path) for path in paths],
            "top_docs": [_ranked_payload(item) for item in docs],
        },
        args.output,
    )


def _cmd_evaluate(args: argparse.Namespace) -> None:
    cfg = _load_config(args.config)
    pipeline = DocumentGraphPipeline.from_defaults(cfg)
    store = pipeline.load_graph(args.graph)
    questions = load_questions(args.questions)
    if args.limit is not None:
        questions = questions[: args.limit]
    top_k = int(args.top_k or cfg.retrieval.top_docs)

    evaluated_questions = []
    ranked_docs_by_question = []
    for index, question in enumerate(questions):
        row: dict[str, Any] = dict(question)
        query_id = str(row.get("id", f"question-{index}"))
        subgraph = pipeline.build_query_subgraph(query_id, str(row["question"]))
        row.setdefault("_seed_doc_ids", list(subgraph.seed_doc_ids[:top_k]))
        evaluated_questions.append(row)
        ranked_docs_by_question.append(
            pipeline.retrieve_documents_from_subgraph(subgraph, top_k=top_k)
        )

    result = RecallEvaluator.evaluate(
        dataset_name=args.dataset_name or Path(args.questions).stem,
        questions=evaluated_questions,
        ranked_docs_by_question=ranked_docs_by_question,
        store=store,
        k=top_k,
        sample_limit=args.sample_limit,
    )
    _emit(result.to_dict(), args.output)


def _cmd_write_config(args: argparse.Namespace) -> None:
    ProjectConfig().to_json(args.output)
    _emit({"output": str(args.output)})


def _cmd_run_qa(args: argparse.Namespace) -> None:
    from brie_rag.qa_pipeline import QAPipeline
    from brie_rag.readers.qa_reader import OpenAICompatibleReader
    from brie_rag.services import load_llm_service

    cfg = _load_config(args.config)
    if args.no_judge:
        cfg.reader.judge_with_llm = False
    pipeline = DocumentGraphPipeline.from_defaults(cfg)
    pipeline.load_graph(args.graph)
    service = load_llm_service(
        args.service_config,
        defaults={
            "base_url": cfg.reader.llm_api_base_url,
            "model": cfg.reader.llm_model,
        },
    )
    reader = OpenAICompatibleReader(cfg.reader, service)
    questions = load_questions(args.questions)
    if args.limit is not None:
        questions = questions[: args.limit]
    result = QAPipeline(pipeline, reader).run_questions(
        questions,
        top_k=int(args.top_k or cfg.reader.retrieval_top_k or cfg.retrieval.top_docs),
        output_path=args.output,
    )
    _emit(result)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BriE-RAG document retrieval")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="Run the bundled offline retrieval demo")
    demo.add_argument("--config")
    demo.add_argument("--corpus", default=DEFAULT_DEMO_CORPUS)
    demo.add_argument("--query", default=DEFAULT_DEMO_QUERY)
    demo.add_argument("--top-k", type=int, default=None)
    demo.add_argument("--output")
    demo.set_defaults(func=_cmd_demo)

    build = subparsers.add_parser("build", help="Build and serialize a document graph")
    build.add_argument("--config")
    build.add_argument("--corpus", required=True)
    build.add_argument("--output", required=True)
    build.set_defaults(func=_cmd_build)

    retrieve = subparsers.add_parser("retrieve", help="Retrieve evidence from a serialized graph")
    retrieve.add_argument("--config")
    retrieve.add_argument("--graph", required=True)
    retrieve.add_argument("--query", required=True)
    retrieve.add_argument("--query-id", default="query")
    retrieve.add_argument("--top-k", type=int, default=None)
    retrieve.add_argument("--output")
    retrieve.set_defaults(func=_cmd_retrieve)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate Recall, FR, and MGR")
    evaluate.add_argument("--config")
    evaluate.add_argument("--graph", required=True)
    evaluate.add_argument("--questions", required=True)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--dataset-name")
    evaluate.add_argument("--top-k", type=int, default=None)
    evaluate.add_argument("--limit", type=int, default=None)
    evaluate.add_argument("--sample-limit", type=int, default=20)
    evaluate.set_defaults(func=_cmd_evaluate)

    write_config = subparsers.add_parser("write-config", help="Write the default configuration")
    write_config.add_argument("--output", required=True)
    write_config.set_defaults(func=_cmd_write_config)

    run_qa = subparsers.add_parser("run-qa", help="Run optional retrieval and LLM QA")
    run_qa.add_argument("--config")
    run_qa.add_argument("--service-config")
    run_qa.add_argument("--graph", required=True)
    run_qa.add_argument("--questions", required=True)
    run_qa.add_argument("--output", required=True)
    run_qa.add_argument("--top-k", type=int, default=None)
    run_qa.add_argument("--limit", type=int, default=None)
    run_qa.add_argument("--no-judge", action="store_true")
    run_qa.set_defaults(func=_cmd_run_qa)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
