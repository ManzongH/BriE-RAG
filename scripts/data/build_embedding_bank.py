from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from brie_rag.backends import HashingTextEmbedder
from brie_rag.data import load_questions
from brie_rag.indexing.serialization import load_graph_store
from brie_rag.policy.artifacts import save_embedding_bank
from brie_rag.retrieval.policy_state import (
    doc_item_to_text,
    document_state_item,
    entity_item_to_text,
    entity_state_item,
)
from brie_rag.training.sft import TransitionPolicyDataset
from brie_rag.training.transition_data import load_transition_examples


def _add_transition_texts(
    inventory: set[str],
    path: str,
    action_doc_text_char_limit: int,
) -> None:
    dataset = TransitionPolicyDataset(
        load_transition_examples(path),
        action_doc_text_char_limit=action_doc_text_char_limit,
    )
    for index in range(len(dataset)):
        item = dataset[index]
        inventory.add(item["query_text"])
        inventory.add(item["current_doc_text"])
        inventory.update(item["candidate_entity_texts"])
        inventory.update(item["candidate_next_doc_texts"])
        inventory.update(item["path_doc_texts"])
        inventory.update(item["path_entity_texts"])


def _add_graph_texts(
    inventory: set[str],
    graph_path: str,
    dataset_name: str,
    action_doc_text_char_limit: int,
) -> None:
    store = load_graph_store(graph_path)
    for doc_id in sorted(store.documents):
        text = doc_item_to_text(document_state_item(doc_id, store, dataset_name))
        inventory.add(text)
        inventory.add(text[:action_doc_text_char_limit])
    for entity_id in sorted(store.entity_nodes):
        inventory.add(entity_item_to_text(entity_state_item(entity_id, store, dataset_name)))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the exact-text policy embedding bank")
    parser.add_argument("--transitions")
    parser.add_argument("--graph")
    parser.add_argument("--questions")
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", choices=("hashing", "openai-compatible"), default="hashing")
    parser.add_argument("--dimension", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--service-config")
    parser.add_argument("--dataset-name", default="")
    parser.add_argument("--action-doc-text-char-limit", type=int, default=800)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.transitions and not args.graph:
        raise ValueError("at least one of --transitions or --graph is required")
    if args.questions and not args.graph:
        raise ValueError("--questions requires --graph")
    if args.dimension <= 0 or args.action_doc_text_char_limit <= 0:
        raise ValueError("dimension and action document text limit must be positive")

    inventory: set[str] = set()
    if args.transitions:
        _add_transition_texts(
            inventory,
            args.transitions,
            args.action_doc_text_char_limit,
        )
    if args.graph:
        _add_graph_texts(
            inventory,
            args.graph,
            args.dataset_name,
            args.action_doc_text_char_limit,
        )
    if args.questions:
        inventory.update(str(row["question"]) for row in load_questions(args.questions))
    texts = sorted(text for text in inventory if text)
    if not texts:
        raise ValueError("the selected inputs contain no policy texts")

    if args.backend == "hashing":
        embedder = HashingTextEmbedder(dimension=args.dimension)
    else:
        from brie_rag.backends.openai_compatible import OpenAICompatibleTextEmbedder
        from brie_rag.services import load_embedding_service

        embedder = OpenAICompatibleTextEmbedder(
            service=load_embedding_service(args.service_config),
            batch_size=args.batch_size,
        )
    matrix = embedder.embed_texts(texts)
    output = Path(args.output)
    save_embedding_bank(
        output,
        {text: matrix[index] for index, text in enumerate(texts)},
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "backend": args.backend,
                "texts": len(texts),
                "dimension": int(matrix.shape[1]),
                "sha256": _sha256(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
