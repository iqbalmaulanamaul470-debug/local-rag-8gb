from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .chunking import adaptive_chunks
from .dedupe import dedupe_chunks
from .extract import extract_text
from .store import upsert_chunks


def _iter_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(
                p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in {".pdf", ".md", ".markdown", ".txt", ".docx"}
            )
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(path)
    return sorted(files)


def ingest_paths(
    paths: list[str | Path],
    *,
    persist_dir: str | Path,
    collection_name: str,
    embed_model: str,
    ollama_base_url: str,
    chunk_target: int = 700,
    chunk_max: int = 1100,
    chunk_min: int = 180,
    chunk_overlap: int = 120,
    force: bool = False,
) -> dict[str, Any]:
    files = _iter_files([Path(p) for p in paths])
    all_chunks: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for path in files:
        try:
            text, meta = extract_text(path)
            chunks = adaptive_chunks(
                text,
                source=meta["source"],
                target_tokens=chunk_target,
                max_tokens=chunk_max,
                min_tokens=chunk_min,
                overlap_tokens=chunk_overlap,
            )
            all_chunks.extend(chunks)
        except Exception as exc:  # keep one bad file from stopping the batch
            errors.append({"source": str(path), "error": str(exc)})

    unique, removed = dedupe_chunks(all_chunks)
    stats = upsert_chunks(
        persist_dir=persist_dir,
        collection_name=collection_name,
        chunks=unique,
        embed_model=embed_model,
        ollama_base_url=ollama_base_url,
    )
    manifest = {
        "files": len(files),
        "chunks_before_dedupe": len(all_chunks),
        "chunks_after_dedupe": len(unique),
        "duplicates_removed": removed,
        "errors": errors,
        **stats,
    }
    # Persist a small manifest next to the Chroma DB for auditability.
    if persist_dir:
        manifest_path = Path(persist_dir) / "ingest-manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
