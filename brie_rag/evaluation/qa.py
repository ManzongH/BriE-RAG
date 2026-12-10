from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any, Dict, Sequence


def normalize_answer(text: Any) -> str:
    value = "" if text is None else str(text).lower()
    value = "".join(character for character in value if character not in string.punctuation)
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(value.split())


def f1_score(prediction: Any, ground_truth: Any) -> tuple[float, float, float]:
    prediction_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if not overlap or not prediction_tokens or not gold_tokens:
        return 0.0, 0.0, 0.0
    precision = overlap / float(len(prediction_tokens))
    recall = overlap / float(len(gold_tokens))
    return 2.0 * precision * recall / (precision + recall), precision, recall


def exact_match_score(prediction: Any, ground_truth: Any) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def contain_accuracy(prediction: Any, ground_truth: Any) -> float:
    prediction_text = normalize_answer(prediction)
    gold_text = normalize_answer(ground_truth)
    return float(bool(prediction_text and gold_text and gold_text in prediction_text))


class QAEvaluator:
    @staticmethod
    def evaluate(predictions: Sequence[Dict[str, Any]]) -> Dict[str, float | int]:
        metrics: Dict[str, float | int] = {
            "question_count": len(predictions),
            "em": 0.0,
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "llm_accuracy": 0.0,
            "contain_accuracy": 0.0,
        }
        for row in predictions:
            prediction = row.get("pred_answer", "")
            gold = row.get("gold_answer", "")
            f1, precision, recall = f1_score(prediction, gold)
            metrics["em"] += exact_match_score(prediction, gold)
            metrics["f1"] += f1
            metrics["precision"] += precision
            metrics["recall"] += recall
            metrics["llm_accuracy"] += float(row.get("llm_accuracy", 0.0) or 0.0)
            metrics["contain_accuracy"] += float(
                row.get("contain_accuracy", contain_accuracy(prediction, gold)) or 0.0
            )
        if predictions:
            for key in (
                "em",
                "f1",
                "precision",
                "recall",
                "llm_accuracy",
                "contain_accuracy",
            ):
                metrics[key] = float(metrics[key]) / float(len(predictions))
        return metrics
