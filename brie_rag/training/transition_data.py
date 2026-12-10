from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import networkx as nx

from brie_rag.evaluation.recall import resolve_gold_doc_ids
from brie_rag.retrieval.policy_state import document_state_item, entity_state_item
from brie_rag.schemas import DocumentGraphStore, doc_node_id, is_doc_node, is_entity_node


@dataclass
class TransitionAction:
    entity_id: str
    next_doc_id: str
    entity_item: dict[str, Any] | None = None
    next_doc_item: dict[str, Any] | None = None


@dataclass
class TransitionTrainingExample:
    question_id: str
    question_text: str
    current_doc_id: str
    path_history: list[tuple[str, str]]
    candidate_actions: list[TransitionAction]
    positive_action_indices: list[int]
    gold_doc_ids: list[str]
    current_doc_item: dict[str, Any] | None = None
    path_history_doc_items: list[dict[str, Any]] = field(default_factory=list)
    path_history_entity_items: list[dict[str, Any]] = field(default_factory=list)
    action_labels: list[float] = field(default_factory=list)
    action_utilities: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class _PathStep:
    current_doc_id: str
    selected_entity_id: str
    next_doc_id: str
    step_index: int


def _shortest_transition_paths(
    start_doc_ids: Iterable[str],
    target_doc_ids: Iterable[str],
    graph: nx.Graph,
    store: DocumentGraphStore,
    max_doc_hops: int = 3,
) -> list[list[_PathStep]]:
    paths: list[list[_PathStep]] = []
    for start_doc_id in list(dict.fromkeys(str(item) for item in start_doc_ids))[:20]:
        start_node = doc_node_id(start_doc_id)
        if start_node not in graph:
            continue
        for target_doc_id in dict.fromkeys(str(item) for item in target_doc_ids):
            target_node = doc_node_id(target_doc_id)
            if target_node not in graph or target_node == start_node:
                continue
            try:
                nodes = nx.shortest_path(graph, start_node, target_node)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue
            if len(nodes) > 2 * max(1, int(max_doc_hops)) + 1:
                continue

            steps: list[_PathStep] = []
            valid = True
            for offset in range(0, len(nodes) - 2, 2):
                current_node, entity_node, next_doc_node = nodes[offset : offset + 3]
                if not (
                    is_doc_node(current_node)
                    and is_entity_node(entity_node)
                    and is_doc_node(next_doc_node)
                ):
                    valid = False
                    break
                steps.append(
                    _PathStep(
                        current_doc_id=store.unwrap_node_id(current_node),
                        selected_entity_id=store.unwrap_node_id(entity_node),
                        next_doc_id=store.unwrap_node_id(next_doc_node),
                        step_index=offset // 2,
                    )
                )
            if valid and steps:
                paths.append(steps)
    return paths


def _edge_weight(graph: nx.Graph, left: str, right: str) -> float:
    return float(graph[left][right].get("weight", 0.0)) if graph.has_edge(left, right) else 0.0


def build_candidate_actions_for_doc(
    current_doc_id: str,
    store: DocumentGraphStore,
    graph: nx.Graph,
    seed_scores: dict[str, float],
    positive_pairs: set[tuple[str, str]],
    max_docs_per_entity: int,
    max_actions: int,
    dataset_name: str = "",
) -> list[TransitionAction]:
    if max_docs_per_entity <= 0 or max_actions <= 0:
        raise ValueError("candidate limits must be positive")
    current_node = doc_node_id(current_doc_id)
    if current_node not in graph:
        return []

    action_keys: list[tuple[str, str]] = []
    for entity_node in graph.neighbors(current_node):
        if not is_entity_node(entity_node):
            continue
        entity_id = store.unwrap_node_id(entity_node)
        linked_doc_ids = {
            store.unwrap_node_id(doc_node)
            for doc_node in graph.neighbors(entity_node)
            if is_doc_node(doc_node)
            and store.unwrap_node_id(doc_node) != current_doc_id
            and store.unwrap_node_id(doc_node) in store.documents
        }
        ordered_doc_ids = sorted(
            linked_doc_ids,
            key=lambda doc_id: (
                (entity_id, doc_id) in positive_pairs,
                float(seed_scores.get(doc_id, 0.0)),
                _edge_weight(graph, entity_node, doc_node_id(doc_id)),
                doc_id,
            ),
            reverse=True,
        )
        action_keys.extend(
            (entity_id, doc_id)
            for doc_id in ordered_doc_ids[: int(max_docs_per_entity)]
        )

    limited_keys: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for key in action_keys:
        if key in seen:
            continue
        limited_keys.append(key)
        seen.add(key)
        if len(limited_keys) >= int(max_actions):
            break
    for key in sorted(positive_pairs):
        if key not in seen:
            limited_keys.append(key)
            seen.add(key)

    return [
        TransitionAction(
            entity_id=entity_id,
            next_doc_id=doc_id,
            entity_item=entity_state_item(entity_id, store, dataset_name),
            next_doc_item=document_state_item(doc_id, store, dataset_name),
        )
        for entity_id, doc_id in limited_keys
        if entity_id in store.entity_nodes and doc_id in store.documents
    ]


def build_transition_data_from_question(
    question: dict[str, Any],
    store: DocumentGraphStore,
    graph: nx.Graph,
    seed_doc_ids: list[str],
    seed_scores: dict[str, float],
    max_docs_per_entity: int,
    max_actions: int,
    dataset_name: str = "",
) -> list[TransitionTrainingExample]:
    gold_doc_ids = [
        str(doc_id)
        for doc_id in (question.get("gold_doc_ids") or resolve_gold_doc_ids(question, store))
        if str(doc_id)
    ]
    if not gold_doc_ids or not seed_doc_ids:
        return []

    paths = _shortest_transition_paths(seed_doc_ids, gold_doc_ids, graph, store)
    examples: list[TransitionTrainingExample] = []
    seen_states: set[tuple[str, tuple[tuple[str, str], ...], tuple[str, str]]] = set()
    for path in paths:
        for step in path:
            path_history = [
                (previous.current_doc_id, previous.selected_entity_id)
                for previous in path[: step.step_index]
            ]
            positive_pair = (step.selected_entity_id, step.next_doc_id)
            state_key = (step.current_doc_id, tuple(path_history), positive_pair)
            if state_key in seen_states:
                continue
            seen_states.add(state_key)
            candidate_actions = build_candidate_actions_for_doc(
                current_doc_id=step.current_doc_id,
                store=store,
                graph=graph,
                seed_scores=seed_scores,
                positive_pairs={positive_pair},
                max_docs_per_entity=max_docs_per_entity,
                max_actions=max_actions,
                dataset_name=dataset_name,
            )
            action_to_index = {
                (action.entity_id, action.next_doc_id): index
                for index, action in enumerate(candidate_actions)
            }
            positive_index = action_to_index.get(positive_pair)
            if positive_index is None:
                continue
            labels = [
                1.0 if index == positive_index else 0.0
                for index in range(len(candidate_actions))
            ]
            examples.append(
                TransitionTrainingExample(
                    question_id=str(question.get("id", "")),
                    question_text=str(question.get("question", "")),
                    current_doc_id=step.current_doc_id,
                    current_doc_item=document_state_item(step.current_doc_id, store, dataset_name),
                    path_history=path_history,
                    path_history_doc_items=[
                        document_state_item(doc_id, store, dataset_name)
                        for doc_id, _ in path_history
                    ],
                    path_history_entity_items=[
                        entity_state_item(entity_id, store, dataset_name)
                        for _, entity_id in path_history
                    ],
                    candidate_actions=candidate_actions,
                    positive_action_indices=[positive_index],
                    gold_doc_ids=gold_doc_ids,
                    action_labels=labels,
                    action_utilities=list(labels),
                )
            )
    return examples


def save_transition_examples(
    path: str | Path,
    examples: Iterable[TransitionTrainingExample],
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for example in examples:
            payload = asdict(example)
            payload["path_history"] = [list(item) for item in example.path_history]
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _example_from_payload(payload: dict[str, Any], source: str) -> TransitionTrainingExample:
    actions = [
        TransitionAction(
            entity_id=str(item["entity_id"]),
            next_doc_id=str(item["next_doc_id"]),
            entity_item=item.get("entity_item"),
            next_doc_item=item.get("next_doc_item"),
        )
        for item in payload.get("candidate_actions", [])
    ]
    positive_indices = [int(index) for index in payload.get("positive_action_indices", [])]
    invalid = [index for index in positive_indices if not 0 <= index < len(actions)]
    if invalid:
        raise ValueError(f"{source}: positive action index out of range: {invalid}")
    positive_set = set(positive_indices)
    default_labels = [1.0 if index in positive_set else 0.0 for index in range(len(actions))]
    labels = [float(value) for value in payload.get("action_labels", default_labels)]
    utilities = [float(value) for value in payload.get("action_utilities", labels)]
    if len(labels) != len(actions) or len(utilities) != len(actions):
        raise ValueError(f"{source}: action label and utility lengths must match candidates")
    return TransitionTrainingExample(
        question_id=str(payload.get("question_id", "")),
        question_text=str(payload.get("question_text", "")),
        current_doc_id=str(payload["current_doc_id"]),
        path_history=[
            (str(doc_id), str(entity_id))
            for doc_id, entity_id in payload.get("path_history", [])
        ],
        candidate_actions=actions,
        positive_action_indices=positive_indices,
        gold_doc_ids=[str(doc_id) for doc_id in payload.get("gold_doc_ids", [])],
        current_doc_item=payload.get("current_doc_item"),
        path_history_doc_items=list(payload.get("path_history_doc_items", [])),
        path_history_entity_items=list(payload.get("path_history_entity_items", [])),
        action_labels=labels,
        action_utilities=utilities,
    )


def load_transition_examples(
    path: str | Path,
    limit: int | None = None,
) -> list[TransitionTrainingExample]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Transition dataset does not exist: {source}")
    examples: list[TransitionTrainingExample] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{source}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"{source}:{line_number}: expected a JSON object")
            examples.append(_example_from_payload(payload, f"{source}:{line_number}"))
            if limit is not None and len(examples) >= int(limit):
                break
    return examples
