from __future__ import annotations

import re
import time
from typing import Any, Sequence

from brie_rag.config import ReaderConfig
from brie_rag.readers.formatter import format_documents_for_reader
from brie_rag.services import ServiceConfig


ANSWER_RE = re.compile(r"<ANSWER>\s*(.*?)\s*</ANSWER>", re.IGNORECASE | re.DOTALL)


def _reader_client(service: ServiceConfig, timeout: float):
    try:
        from openai import OpenAI
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "QA reading requires the 'brie-rag[llm]' extra."
        ) from exc
    return OpenAI(
        api_key=service.api_key,
        base_url=service.base_url,
        timeout=float(timeout),
        max_retries=0,
    )


class OpenAICompatibleReader:
    def __init__(
        self,
        config: ReaderConfig,
        service: ServiceConfig,
        client: Any | None = None,
    ) -> None:
        self.config = config
        self.service = service
        self.client = client or _reader_client(service, config.timeout_sec)

    @staticmethod
    def _extract_answer(content: str) -> str:
        match = ANSWER_RE.search(str(content or ""))
        return match.group(1).strip() if match else str(content or "").strip()

    def _call(self, messages: list[dict[str, str]], temperature: float) -> str:
        last_error: Exception | None = None
        for attempt in range(max(1, int(self.config.max_retries))):
            try:
                kwargs = {
                    "model": self.service.model,
                    "messages": messages,
                    "temperature": float(temperature),
                    "timeout": float(self.config.timeout_sec),
                }
                if self.service.extra_body:
                    kwargs["extra_body"] = self.service.extra_body
                response = self.client.chat.completions.create(**kwargs)
                content = str(response.choices[0].message.content or "").strip()
                if content:
                    return content
                raise RuntimeError("Empty LLM response")
            except Exception as exc:  # pragma: no cover - external service branch
                last_error = exc
                if attempt + 1 < max(1, int(self.config.max_retries)):
                    time.sleep(float(self.config.retry_backoff) ** attempt)
        raise RuntimeError(f"Reader request failed after retries: {last_error}") from last_error

    def answer_question(
        self,
        question: str,
        docs: Sequence[dict[str, str]],
    ) -> dict[str, Any]:
        context, used_doc_ids = format_documents_for_reader(
            docs[: int(self.config.retrieval_top_k)],
            max_chars=max(1, int(self.config.max_context_tokens)) * 4,
        )
        prompt = (
            "Answer the question using only the supplied documents. "
            "If the documents do not support an answer, return unknown. "
            "Return only <ANSWER>short answer</ANSWER>.\n\n"
            f"Documents:\n{context}\n\nQuestion: {question}"
        )
        response = self._call(
            [
                {"role": "system", "content": "You are a context-grounded QA reader."},
                {"role": "user", "content": prompt},
            ],
            self.config.temperature,
        )
        return {
            "pred_answer": self._extract_answer(response),
            "answer_was_refined": False,
            "reader_context_token_count": max(1, len(context) // 4) if context else 0,
            "reader_used_doc_ids": used_doc_ids,
        }

    def judge_answer(self, predicted_answer: str, gold_answer: str) -> float:
        if not self.config.judge_with_llm:
            return 0.0
        prompt = (
            "Decide whether the predicted answer is semantically correct relative to the gold answer. "
            "Return only correct or incorrect.\n"
            f"Predicted: {predicted_answer}\nGold: {gold_answer}"
        )
        response = self._call(
            [
                {"role": "system", "content": "You are a strict answer evaluator."},
                {"role": "user", "content": prompt},
            ],
            0.0,
        ).lower()
        return 0.0 if "incorrect" in response else 1.0


OpenAIReader = OpenAICompatibleReader
