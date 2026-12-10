from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from brie_rag.evaluation.qa import QAEvaluator, contain_accuracy
from brie_rag.evaluation.recall import RecallEvaluator


class QAPipeline:
    def __init__(self, retrieval_pipeline: Any, reader: Any) -> None:
        self.retrieval_pipeline = retrieval_pipeline
        self.reader = reader

    def run_questions(
        self,
        questions: Sequence[dict],
        top_k: int,
        output_path: str | Path | None = None,
    ) -> dict[str, Any]:
        if self.retrieval_pipeline.graph_store is None:
            raise RuntimeError("Load or build a graph before running QA")
        store = self.retrieval_pipeline.graph_store
        evaluated_questions = []
        ranked_docs_by_question = []
        predictions = []
        for index, question in enumerate(questions):
            row = dict(question)
            question_id = str(row.get("id", f"question-{index}"))
            question_text = str(row.get("question", ""))
            subgraph = self.retrieval_pipeline.build_query_subgraph(question_id, question_text)
            row.setdefault("_seed_doc_ids", list(subgraph.seed_doc_ids[:top_k]))
            ranked = self.retrieval_pipeline.retrieve_documents_from_subgraph(
                subgraph,
                top_k=top_k,
            )
            evaluated_questions.append(row)
            ranked_docs_by_question.append(ranked)
            docs = [
                {
                    "id": item.doc_id,
                    "title": store.documents[item.doc_id].title,
                    "context": store.documents[item.doc_id].text,
                }
                for item in ranked[:top_k]
                if item.doc_id in store.documents
            ]
            gold_answer = str(row.get("answer", row.get("gold_answer", "")))
            error = ""
            try:
                answer = dict(self.reader.answer_question(question_text, docs))
                predicted_answer = str(answer.get("pred_answer", ""))
                llm_accuracy = (
                    float(self.reader.judge_answer(predicted_answer, gold_answer))
                    if gold_answer and hasattr(self.reader, "judge_answer")
                    else 0.0
                )
            except Exception as exc:  # pragma: no cover - external service branch
                answer = {}
                predicted_answer = ""
                llm_accuracy = 0.0
                error = str(exc)
            predictions.append(
                {
                    "question_id": question_id,
                    "question": question_text,
                    "gold_answer": gold_answer,
                    "pred_answer": predicted_answer,
                    "llm_accuracy": llm_accuracy,
                    "contain_accuracy": contain_accuracy(predicted_answer, gold_answer),
                    "retrieved_doc_ids": [item.doc_id for item in ranked[:top_k]],
                    "error": error,
                    **answer,
                }
            )

        retrieval_metrics = RecallEvaluator.evaluate(
            dataset_name="qa",
            questions=evaluated_questions,
            ranked_docs_by_question=ranked_docs_by_question,
            store=store,
            k=top_k,
        ).to_dict()
        payload = {
            "question_count": len(questions),
            "top_k": top_k,
            "retrieval_metrics": retrieval_metrics,
            "qa_metrics": QAEvaluator.evaluate(predictions),
            "predictions": predictions,
        }
        if output_path is not None:
            target = Path(output_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        return payload
