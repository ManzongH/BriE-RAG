from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class ServiceConfig:
    api_key: str = field(repr=False)
    base_url: str
    model: str
    extra_body: dict[str, Any] = field(default_factory=dict)


def _file_defaults(path: str | Path | None, section: str) -> dict[str, Any]:
    if path is None:
        return {}
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Service configuration does not exist: {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source}: invalid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get(section, {}), dict):
        raise ValueError(f"{source}: service section '{section}' must be an object")
    values = dict(payload.get(section, {}))
    forbidden = {
        key
        for key in values
        if any(token in key.lower() for token in ("api_key", "secret", "password", "token"))
    }
    if forbidden:
        raise ValueError(
            f"{source}: secret fields are not allowed in service files: {sorted(forbidden)}"
        )
    return values


def _load_service(
    section: str,
    prefix: str,
    path: str | Path | None,
    defaults: Mapping[str, Any] | None,
) -> ServiceConfig:
    values = dict(defaults or {})
    values.update(_file_defaults(path, section))
    key_var = f"BRIE_RAG_{prefix}_API_KEY"
    url_var = f"BRIE_RAG_{prefix}_BASE_URL"
    model_var = f"BRIE_RAG_{prefix}_MODEL"
    api_key = os.getenv(key_var, "").strip()
    base_url = os.getenv(url_var, "").strip() or str(values.get("base_url", "")).strip()
    model = os.getenv(model_var, "").strip() or str(values.get("model", "")).strip()
    if not api_key:
        raise ValueError(f"Missing required environment variable {key_var}")
    if not base_url:
        raise ValueError(f"Missing {url_var} or non-secret service default 'base_url'")
    if not model:
        raise ValueError(f"Missing {model_var} or non-secret service default 'model'")
    extra_body = values.get("extra_body", {})
    if not isinstance(extra_body, dict):
        raise ValueError(f"Service section '{section}' field 'extra_body' must be an object")
    return ServiceConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
        extra_body=dict(extra_body),
    )


def load_llm_service(
    path: str | Path | None = None,
    defaults: Mapping[str, Any] | None = None,
) -> ServiceConfig:
    return _load_service("llm", "LLM", path, defaults)


def load_embedding_service(
    path: str | Path | None = None,
    defaults: Mapping[str, Any] | None = None,
) -> ServiceConfig:
    return _load_service("embedding", "EMBEDDING", path, defaults)
