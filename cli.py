from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich import print as rprint

from .chunking import adaptive_chunks
from .config import load_config
from .ingest import ingest_paths
from .query import query_json

app = typer.Typer(help="local-rag-8gb: small local RAG for 8GB machines.")


@app.command()
def ingest(
    paths: list[Path] = typer.Argument(..., exists=True, help="Files or directories to ingest."),
    config: Optional[Path] = typer.Option(None, "--config", help="Path to config.yaml."),
    force: bool = typer.Option(False, "--force", help="Re-embed even if content hashes exist."),
) -> None:
    """Ingest PDF/Markdown/TXT/DOCX files into ChromaDB."""
    cfg = load_config(config)
    manifest = ingest_paths(
        paths,
        persist_dir=cfg["persist_dir"],
        collection_name=cfg["collection"],
        embed_model=cfg["embed_model"],
        ollama_base_url=cfg["ollama_base_url"],
        chunk_target=cfg["chunk"]["target_tokens"],
        chunk_max=cfg["chunk"]["max_tokens"],
        chunk_min=cfg["chunk"]["min_tokens"],
        chunk_overlap=cfg["chunk"]["overlap_tokens"],
        force=force,
    )
    rprint(manifest)


@app.command()
def query(
    question: str,
    config: Optional[Path] = typer.Option(None, "--config", help="Path to config.yaml."),
    top_k: Optional[int] = typer.Option(None, "--top-k", help="Number of chunks to return."),
    answer: bool = typer.Option(False, "--answer", help="Generate a local answer with the chat model."),
) -> None:
    """Retrieve context and print JSON for Hermes/Claude Code."""
    cfg = load_config(config)
    k = top_k or cfg["retrieval"]["top_k"]
    out = query_json(
        question,
        persist_dir=cfg["persist_dir"],
        collection_name=cfg["collection"],
        embed_model=cfg["embed_model"],
        ollama_base_url=cfg["ollama_base_url"],
        top_k=k,
        answer=answer,
        chat_model=cfg.get("chat_model"),
    )
    typer.echo(json_dumps(out))


def json_dumps(obj) -> str:
    import json

    return json.dumps(obj, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    app()
