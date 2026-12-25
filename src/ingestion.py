"""Document loading and chunking.

Why chunking matters: a retriever cannot return a whole 50-page document
for every question. We split documents into small, overlapping chunks so
retrieval can return exactly the paragraph that answers the question,
and every answer can cite that paragraph.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    doc_id: str          # file name without extension, e.g. "leave_policy"
    title: str           # first markdown heading, or the doc_id
    text: str


@dataclass
class Chunk:
    chunk_id: str        # e.g. "leave_policy#2"
    doc_id: str
    title: str
    text: str


def load_documents(folder: str | Path) -> list[Document]:
    """Load every .md / .txt file in a folder as a Document."""
    folder = Path(folder)
    documents: list[Document] = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8").strip()
        heading = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
        title = heading.group(1).strip() if heading else path.stem
        documents.append(Document(doc_id=path.stem, title=title, text=text))
    if not documents:
        raise ValueError(f"No .md or .txt documents found in {folder}")
    return documents


def _split_sentences(text: str) -> list[str]:
    # Drop markdown headings; keep the sentences that carry information.
    lines = [ln.strip() for ln in text.splitlines() if not ln.strip().startswith("#")]
    cleaned = " ".join(lines)
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    return [s.strip() for s in sentences if len(s.strip()) > 15]


def chunk_documents(
    documents: list[Document],
    max_words: int = 90,
    overlap_words: int = 25,
) -> list[Chunk]:
    """Split documents into overlapping, sentence-aware chunks.

    Overlap means the end of one chunk repeats at the start of the next,
    so an answer that sits on a chunk boundary is never cut in half.
    """
    chunks: list[Chunk] = []
    for doc in documents:
        sentences = _split_sentences(doc.text)
        current: list[str] = []
        current_words = 0
        index = 0

        def flush() -> None:
            nonlocal index
            if current:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}#{index}",
                        doc_id=doc.doc_id,
                        title=doc.title,
                        text=" ".join(current),
                    )
                )
                index += 1

        for sentence in sentences:
            words = len(sentence.split())
            if current and current_words + words > max_words:
                flush()
                # Keep the last sentences as overlap for the next chunk.
                overlap: list[str] = []
                overlap_count = 0
                for prev in reversed(current):
                    overlap.insert(0, prev)
                    overlap_count += len(prev.split())
                    if overlap_count >= overlap_words:
                        break
                current = overlap
                current_words = overlap_count
            current.append(sentence)
            current_words += words
        flush()
    return chunks
