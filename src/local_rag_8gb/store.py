from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import httpx


def embed_texts(base_url: str, model: str, texts: list[str], batch_size: int = 16) -> list[list[float]]:
    """Embed texts with Ollama's /api/embed endpoint."""
    embeddings: list[list[float]] = []
    with httpx.Client(timeout=180.0) as client:
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            resp = client.post(
                f"{base_url.rstrip('/')}/api/embed",
                json={"model": model, "input": batch},
            )
            resp.raise_for_status()
            data = resp.json()
            # Ollama returns {"embeddings": [[...], ...]} for /api/embed.
            values = data.get("embeddings") or data.get("data") or []
            if len(values) != len(batch):
                raise RuntimeError(f"Embedding count mismatch: expected {len(batch)}, got {len(values)}")
            embeddings.extend(values)
    return embeddings


def upsert_chunks(
    persist_dir: str | Path,
    collection_name: str,
    chunks: Iterable[dict[str, Any]],
    embed_model: str,
    ollama_base_url: str,
) -> dict[str, int]:
    import chromadb

    chunks = list(chunks)
    if not chunks:
        return {"upserted": 0, "skipped": 0}

    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = client.get_or_create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})

    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(ollama_base_url, embed_model, texts)

    ids: list[str] = []
    metadatas: list[dict[str, Any]] = []
    documents: list[str] = []
    for i, chunk in enumerate(chunks):
        meta = dict(chunk.get("metadata", {}))
        meta["chunk_index"] = int(meta.get("chunk_index", i))
        # Stable id: content hash plus source/index.
        import hashlib

        raw = f"{meta.get('source', '')}|{meta.get('chunk_index', i)}|{chunk['text']}"
        chunk_id = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        ids.append(chunk_id)
        metadatas.append(meta)
        documents.append(chunk["text"])

    collection.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
    return {"upserted": len(ids), "skipped": 0}
