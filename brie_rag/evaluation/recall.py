from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Sequence

from brie_rag.schemas import DocumentGraphStore, RankedDocument
from brie_rag.utils.text import canonicalize_for_match, normalize_text


def _token_overlap_ratio(left: str, right: str) -> float:
    left_tokens = set(normalize_text(left).split())
    right_tokens = set(normalize_text(right).split())
    if not left_tokens or not right_tokens:
        return 0.0
    return float(len(left_tokens & right_tokens)) / float(len(left_tokens))


def _paragraph_reference(paragraph: dict) -> Any:
    for key in ("idx", "id", "doc_id", "paragraph_id"):
        if key in paragraph:
            return paragraph[key]
    return None


def _fact_title_and_text(fact: Any) -> tuple[str, str]:
    if isinstance(fact, dict):
        title = fact.get("title", "")
        text = (
            fact.get("doc", "")
            or fact.get("text", "")
            or fact.get("paragraph_text", "")
            or fact.get("sentence", "")
        )
        return str(title), str(text)
    if isinstance(fact, (list, tuple)) and fact:
        return str(fact[0]), ""
    return "", ""


def resolve_gold_doc_ids(question: dict, store: DocumentGraphStore) -> List[str]:
    """Resolve common multi-hop QA gold-document schemas to graph document IDs."""
    title_to_doc_ids: Dict[str, List[str]] = {}
    for doc_id, document in store.documents.items():
        title_key = canonicalize_for_match(document.title)
        title_to_doc_ids.setdefault(title_key, []).append(doc_id)

    explicit_refs = question.get("gold_doc_ids") or question.get("supporting_doc_ids") or []
    paragraphs = [item for item in (question.get("paragraphs") or []) if isinstance(item, dict)]
    paragraphs_by_ref = {
        str(reference): paragraph
        for paragraph in paragraphs
        if (reference := _paragraph_reference(paragraph)) is not None
    }

    facts: List[Any] = list(question.get("support_facts") or [])
    if not facts and explicit_refs:
        for reference in explicit_refs:
            direct_id = str(reference)
            if direct_id in store.documents:
                facts.append({"doc_id": direct_id})
                continue
            paragraph = paragraphs_by_ref.get(direct_id)
            if paragraph is not None:
                facts.append(paragraph)
    if not facts and paragraphs:
        facts.extend(item for item in paragraphs if item.get("is_supporting"))

    gold_doc_ids: List[str] = []
    for fact in facts:
        if isinstance(fact, dict):
            direct_id = str(fact.get("doc_id", ""))
            if direct_id in store.documents:
                gold_doc_ids.append(direct_id)
                continue

        title, fact_text = _fact_title_and_text(fact)
        candidates = title_to_doc_ids.get(canonicalize_for_match(title), [])
        if not candidates:
            continue
        if len(candidates) == 1:
            gold_doc_ids.append(candidates[0])
            continue
        best_doc_id = max(
            candidates,
            key=lambda doc_id: _token_overlap_ratio(fact_text, store.documents[doc_id].text),
        )
        gold_doc_ids.append(best_doc_id)

    return list(dict.fromkeys(gold_doc_ids))


@dataclass
class RecallAtKResult:
    dataset_name: str
    k: int
    question_count: int
    avg_recall: float
    support_set_success: float
    all_gold_doc_recall_rate: float
    missing_gold_questions: int
    samples: List[dict] = field(default_factory=list)
    doc_recall: float = 0.0
    full_recall: float = 0.0
    missing_gold_recovery: float = 0.0
    missing_gold_recovery_at_k: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class RecallEvaluator:
    @staticmethod
    def evaluate(
        dataset_name: str,
        questions: Sequence[dict],
        ranked_docs_by_question: Sequence[List[RankedDocument]],
        store: DocumentGraphStore,
        k: int,
        sample_limit: int = 20,
    ) -> RecallAtKResult:
        if len(questions) != len(ranked_docs_by_question):
            raise ValueError("questions and ranked_docs_by_question must have equal lengths")
        if k <= 0:
            raise ValueError("k must be positive")

        recalls: List[float] = []
        successes: List[float] = []
        recoveries: List[float] = []
        samples: List[dict] = []
        missing_gold_questions = 0

        for question, ranked_docs in zip(questions, ranked_docs_by_question):
            gold_doc_ids = resolve_gold_doc_ids(question, store)
            if not gold_doc_ids:
                missing_gold_questions += 1
                continue

            predicted_doc_ids = [item.doc_id for item in ranked_docs[:k]]
            gold_set = set(gold_doc_ids)
            predicted_set = set(predicted_doc_ids)
            hits = len(gold_set & predicted_set)
            recall = float(hits) / float(len(gold_set))
            full_recall = 1.0 if hits == len(gold_set) else 0.0

            seed_doc_ids = question.get("seed_doc_ids") or question.get("_seed_doc_ids") or []
            seed_set = {str(doc_id) for doc_id in seed_doc_ids[:k] if str(doc_id)}
            missed_by_seed = gold_set - seed_set if seed_set else gold_set
            recovery = float(len(missed_by_seed & predicted_set)) / float(max(1, len(missed_by_seed)))

            recalls.append(recall)
            successes.append(full_recall)
            recoveries.append(recovery)
            if len(samples) < sample_limit:
                samples.append(
                    {
                        "question_id": question.get("id"),
                        "question": question.get("question", ""),
                        "gold_doc_ids": gold_doc_ids,
                        "predicted_doc_ids": predicted_doc_ids,
                        "recall": recall,
                        "success": full_recall,
                        "missing_gold_recovery": recovery,
                    }
                )

        question_count = len(recalls)
        denominator = float(question_count) if question_count else 1.0
        doc_recall = sum(recalls) / denominator if question_count else 0.0
        full_recall = sum(successes) / denominator if question_count else 0.0
        missing_gold_recovery = sum(recoveries) / denominator if question_count else 0.0
        return RecallAtKResult(
            dataset_name=dataset_name,
            k=k,
            question_count=question_count,
            avg_recall=doc_recall,
            support_set_success=full_recall,
            all_gold_doc_recall_rate=full_recall,
            missing_gold_questions=missing_gold_questions,
            samples=samples,
            doc_recall=doc_recall,
            full_recall=full_recall,
            missing_gold_recovery=missing_gold_recovery,
            missing_gold_recovery_at_k=missing_gold_recovery,
        )
