from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "ollama_base_url": "http://127.0.0.1:11434",
    "embed_model": "nomic-embed-text",
    "chat_model": "qwen2.5:3b",
    "collection": "local_rag_8gb",
    "persist_dir": "./data/chroma",
    "docs_dir": "./docs",
    "chunk": {
        "target_tokens": 700,
        "max_tokens": 1100,
        "min_tokens": 180,
        "overlap_tokens": 120,
    },
    "retrieval": {"top_k": 6},
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    cfg = _deep_merge(DEFAULTS, {})
    if path is None:
        candidates = [Path("config.yaml"), Path("config.example.yaml")]
        path = next((p for p in candidates if p.exists()), None)
    if path is not None:
        p = Path(path)
        if p.exists():
            loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            if not isinstance(loaded, dict):
                raise ValueError(f"Config must be a mapping: {p}")
            cfg = _deep_merge(cfg, loaded)
    return cfg
