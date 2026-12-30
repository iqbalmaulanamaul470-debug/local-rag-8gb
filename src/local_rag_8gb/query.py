from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from .config import load_config


def embed_query(base_url: str, model: str, text: str) -> list[float]:
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{base_url.rstrip('/')}/api/embed", json={"model": model, "input": text})
        resp.raise_for_status()
        data = resp.json()
    values = data.get("embeddings") or data.get("data") or []
    if not values:
        raise RuntimeError("Ollama returned no embedding")
    return values[0]


def retrieve(
    persist_dir: str | Path,
    collection_name: str,
    query: str,
    *,
    embed_model: str,
    ollama_base_url: str,
    top_k: int = 6,
) -> dict[str, Any]:
    import chromadb

    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = client.get_collection(name=collection_name)
    vector = embed_query(ollama_base_url, embed_model, query)
    result = collection.query(query_embeddings=[vector], n_results=top_k)

    documents = result.get("documents") or [[]]
    metadatas = result.get("metadatas") or [[]]
    distances = result.get("distances") or [[]]
    ids = result.get("ids") or [[]]

    results: list[dict[str, Any]] = []
    for i in range(len(ids[0]) if ids else 0):
        results.append(
            {
                "id": ids[0][i],
                "text": documents[0][i] if documents and i < len(documents[0]) else "",
                "metadata": metadatas[0][i] if metadatas and i < len(metadatas[0]) else {},
                "distance": distances[0][i] if distances and i < len(distances[0]) else None,
            }
        )
    return {"query": query, "model": embed_model, "count": len(results), "results": results}


def build_prompt(query: str, results: list[dict[str, Any]]) -> str:
    parts = ["Use the following context to answer the question. If the context does not contain the answer, say that the context is insufficient."]
    for r in results:
        src = r.get("metadata", {}).get("source", "unknown")
        parts.append(f"[{src}]\n{r.get('text', '')}")
    parts.append(f"\nQuestion: {query}")
    return "\n\n".join(parts)


def answer_question(
    base_url: str,
    model: str,
    query: str,
    results: list[dict[str, Any]],
    *,
    timeout: float = 180.0,
) -> str:
    prompt = build_prompt(query, results)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Answer using only the provided context. Be concise. If the context is insufficient, say so."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
    }
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(f"{base_url.rstrip('/')}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
    return data.get("message", {}).get("content", "")


def query_json(
    question: str,
    *,
    persist_dir: str | Path,
    collection_name: str,
    embed_model: str,
    ollama_base_url: str,
    top_k: int = 6,
    answer: bool = False,
    chat_model: str | None = None,
) -> dict[str, Any]:
    out = retrieve(
        persist_dir=persist_dir,
        collection_name=collection_name,
        query=question,
        embed_model=embed_model,
        ollama_base_url=ollama_base_url,
        top_k=top_k,
    )
    if answer:
        out["answer"] = answer_question(
            ollama_base_url,
            chat_model or "qwen2.5:3b",
            question,
            out["results"],
        )
    out["prompt_for_llm"] = build_prompt(question, out["results"])
    return out
