from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List


def _validate_question(row: Any, path: Path, location: str) -> dict:
    if not isinstance(row, dict):
        raise ValueError(f"{path}:{location}: expected a JSON object")
    if not str(row.get("question", "")).strip():
        raise ValueError(f"{path}:{location}: missing logical field 'question'")
    return row


def load_questions(path: str | Path) -> List[dict]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Question file does not exist: {source}")

    if source.suffix.lower() == ".jsonl":
        rows: List[dict] = []
        with source.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{source}:{line_number}: invalid JSON: {exc.msg}") from exc
                rows.append(_validate_question(row, source, str(line_number)))
        return rows

    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source}: invalid JSON: {exc.msg}") from exc
    if isinstance(payload, dict):
        payload = payload.get("questions", payload.get("data"))
    if not isinstance(payload, list):
        raise ValueError(f"{source}: expected a JSON array or an object with 'questions'")
    return [_validate_question(row, source, str(index)) for index, row in enumerate(payload)]
