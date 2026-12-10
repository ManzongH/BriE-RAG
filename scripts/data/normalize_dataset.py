from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


def _load_records(path: Path, container_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    if path.suffix.lower() == ".jsonl":
        records = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"{path}:{line_number}: expected a JSON object")
                records.append(record)
        return records

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc.msg}") from exc
    if isinstance(payload, dict):
        payload = next((payload[key] for key in container_keys if key in payload), None)
    if not isinstance(payload, list):
        names = ", ".join(repr(key) for key in container_keys)
        raise ValueError(f"{path}: expected a JSON array or an object containing {names}")
    if not all(isinstance(record, dict) for record in payload):
        raise ValueError(f"{path}: every record must be a JSON object")
    return payload


def _normalize_corpus(records: list[dict[str, Any]], source: Path) -> list[dict[str, Any]]:
    normalized = []
    seen_ids: set[str] = set()
    consumed = {"id", "title", "context", "text", "abstract"}
    for index, record in enumerate(records, start=1):
        doc_id = str(record.get("id", "")).strip()
        title = str(record.get("title", "") or "").strip()
        context = str(
            record.get("context") or record.get("text") or record.get("abstract") or ""
        ).strip()
        if not doc_id:
            raise ValueError(f"{source}:{index}: corpus record is missing 'id'")
        if doc_id in seen_ids:
            raise ValueError(f"{source}:{index}: duplicate document id {doc_id!r}")
        if not context:
            raise ValueError(f"{source}:{index}: document {doc_id!r} has no text")
        row = {"id": doc_id, "title": title, "context": context}
        row.update({key: value for key, value in record.items() if key not in consumed})
        normalized.append(row)
        seen_ids.add(doc_id)
    if not normalized:
        raise ValueError(f"{source}: corpus is empty")
    return normalized


def _normalize_questions(
    records: list[dict[str, Any]],
    source: Path,
    corpus_ids: set[str],
) -> list[dict[str, Any]]:
    normalized = []
    seen_ids: set[str] = set()
    for index, record in enumerate(records, start=1):
        question_id = str(record.get("id", "")).strip()
        question = str(record.get("question", "") or "").strip()
        if not question_id:
            raise ValueError(f"{source}:{index}: question record is missing 'id'")
        if question_id in seen_ids:
            raise ValueError(f"{source}:{index}: duplicate question id {question_id!r}")
        if not question:
            raise ValueError(f"{source}:{index}: question {question_id!r} has no text")

        explicit_ids = record.get("gold_doc_ids") or record.get("supporting_doc_ids") or []
        support_facts = record.get("support_facts") or []
        if not explicit_ids and not support_facts:
            raise ValueError(
                f"{source}:{index}: question {question_id!r} has no gold document annotation"
            )
        if explicit_ids and not isinstance(explicit_ids, list):
            raise ValueError(f"{source}:{index}: gold document ids must be a list")
        missing = sorted({str(doc_id) for doc_id in explicit_ids} - corpus_ids)
        if missing:
            raise ValueError(
                f"{source}:{index}: question {question_id!r} references unknown documents {missing}"
            )

        row = dict(record)
        row["id"] = question_id
        row["question"] = question
        if "supporting_doc_ids" in row:
            row["supporting_doc_ids"] = [str(doc_id) for doc_id in row["supporting_doc_ids"]]
        if "gold_doc_ids" in row:
            row["gold_doc_ids"] = [str(doc_id) for doc_id in row["gold_doc_ids"]]
        normalized.append(row)
        seen_ids.add(question_id)
    if not normalized:
        raise ValueError(f"{source}: question set is empty")
    return normalized


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Normalize and validate BriE-RAG data")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    corpus_source = Path(args.corpus)
    question_source = Path(args.questions)
    output_dir = Path(args.output_dir)
    corpus = _normalize_corpus(
        _load_records(corpus_source, ("documents", "corpus", "data")),
        corpus_source,
    )
    questions = _normalize_questions(
        _load_records(question_source, ("questions", "data")),
        question_source,
        {row["id"] for row in corpus},
    )
    corpus_output = output_dir / "corpus.jsonl"
    question_output = output_dir / "questions.jsonl"
    _write_jsonl(corpus_output, corpus)
    _write_jsonl(question_output, questions)
    print(
        json.dumps(
            {
                "documents": len(corpus),
                "questions": len(questions),
                "corpus": str(corpus_output),
                "corpus_sha256": _sha256(corpus_output),
                "question_file": str(question_output),
                "questions_sha256": _sha256(question_output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
