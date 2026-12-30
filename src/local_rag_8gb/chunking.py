from __future__ import annotations

import re
from typing import Any


def estimate_tokens(text: str) -> int:
    # Cheap, dependency-free estimate. 1 token ~= 4 characters is a common
    # rough approximation; it is intentionally conservative for mixed text.
    return max(1, len(text) // 4)


def _markdown_sections(text: str) -> list[str]:
    lines = text.splitlines()
    sections: list[str] = []
    current: list[str] = []
    heading = re.compile(r"^#{1,6}\s+")
    for line in lines:
        if heading.match(line) and current:
            sections.append("\n".join(current).strip())
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append("\n".join(current).strip())
    return [s for s in sections if s]


def _paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]


def _split_long(text: str, max_words: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    out: list[str] = []
    current: list[str] = []
    for word in words:
        current.append(word)
        if len(current) >= max_words:
            out.append(" ".join(current))
            current = []
    if current:
        out.append(" ".join(current))
    return out


def adaptive_chunks(
    text: str,
    source: str,
    *,
    target_tokens: int = 700,
    max_tokens: int = 1100,
    min_tokens: int = 180,
    overlap_tokens: int = 120,
) -> list[dict[str, Any]]:
    """Create chunks with a simple adaptive budget.

    Markdown headings become section boundaries. Paragraphs are packed into a
    target-sized chunk, oversized paragraphs are split, and small trailing
    sections are merged when possible.
    """
    if not text or not text.strip():
        return []

    target_words = max(40, int(target_tokens * 0.75))
    max_words = max(target_words + 1, int(max_tokens * 0.75))
    min_words = max(20, int(min_tokens * 0.75))
    overlap_words = max(0, int(overlap_tokens * 0.75))

    raw_units: list[str] = []
    if re.search(r"^#{1,6}\s+", text, flags=re.MULTILINE):
        raw_units = _markdown_sections(text)
    else:
        raw_units = _paragraphs(text)

    # Split oversized units first.
    units: list[str] = []
    for unit in raw_units:
        units.extend(_split_long(unit, max_words))

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    def flush() -> None:
        nonlocal current, current_words
        if current:
            piece = "\n\n".join(current).strip()
            if piece:
                chunks.append(piece)
        current = []
        current_words = 0

    for unit in units:
        unit_words = len(unit.split())
        if current_words + unit_words > max_words and current:
            flush()
        if unit_words > max_words:
            # Unit is already split; keep it as its own chunk.
            flush()
            chunks.append(unit)
            continue
        if current and current_words + unit_words < min_words and len(chunks) > 0:
            current.append(unit)
            current_words += unit_words
            continue
        if current:
            flush()
        current = [unit]
        current_words = unit_words
    flush()

    # Merge tiny chunks with the previous chunk, and add overlap between chunks.
    merged: list[str] = []
    for chunk in chunks:
        words = chunk.split()
        if merged and len(words) < min_words:
            prev = merged[-1]
            merged[-1] = (prev + "\n\n" + chunk).strip()
            continue
        merged.append(chunk)

    if not merged:
        return []

    # Add a small overlap by prepending tail words to the next chunk.
    result: list[dict[str, Any]] = []
    for i, chunk in enumerate(merged):
        text_out = chunk
        if i > 0 and overlap_words:
            prev_words = merged[i - 1].split()
            tail = " ".join(prev_words[-overlap_words:])
            text_out = f"{tail}\n\n{chunk}" if tail else chunk
        result.append(
            {
                "text": text_out,
                "metadata": {
                    "source": source,
                    "chunk_index": i,
                    "token_estimate": estimate_tokens(text_out),
                },
            }
        )
    return result
