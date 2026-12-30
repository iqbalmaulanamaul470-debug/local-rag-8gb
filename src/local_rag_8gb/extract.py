from __future__ import annotations

from pathlib import Path
from typing import Any


def _extract_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n\n".join(pages)


def _extract_docx(path: Path) -> str:
    from docx import Document

    doc = Document(str(path))
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            parts.append("\t".join(cell.text for cell in row.cells))
    return "\n".join(parts)


def _extract_plain(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def extract_text(path: str | Path) -> tuple[str, dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        text = _extract_pdf(p)
        meta: dict[str, Any] = {"source": str(p), "type": "pdf"}
    elif suffix == ".docx":
        text = _extract_docx(p)
        meta = {"source": str(p), "type": "docx"}
    elif suffix in {".md", ".markdown", ".txt"}:
        text = _extract_plain(p)
        meta = {"source": str(p), "type": suffix.lstrip(".")}
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    return text, meta
