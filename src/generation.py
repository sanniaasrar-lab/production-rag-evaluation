"""Answer generation with citations.

Default mode (no API key): extractive answering. The system picks the
sentences from the retrieved chunks that best match the question and
returns them with citations like [leave_policy#1]. Extractive answers
cannot hallucinate, which makes them a safe baseline.

Optional mode: if OPENAI_API_KEY is set in the environment and the
`openai` package is installed, the retrieved chunks are sent to an
OpenAI chat model with a strict "answer only from the context, cite
every claim" prompt. The key is read from the environment only --
never hardcode a key in code.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from .retrieval import SearchResult, tokenize


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)
    sources: list[SearchResult] = field(default_factory=list)
    mode: str = "extractive"   # or "openai"


def _sentence_score(sentence: str, query_terms: set[str]) -> int:
    return len(query_terms & set(tokenize(sentence)))


def _extractive_answer(question: str, results: list[SearchResult]) -> Answer:
    query_terms = set(tokenize(question))
    candidates: list[tuple[int, str, str]] = []  # (score, sentence, chunk_id)
    for result in results:
        for sentence in re.split(r"(?<=[.!?])\s+", result.chunk.text):
            sentence = sentence.strip()
            if len(sentence) < 20:
                continue
            candidates.append(
                (_sentence_score(sentence, query_terms), sentence, result.chunk.chunk_id)
            )
    candidates.sort(key=lambda item: item[0], reverse=True)

    picked: list[tuple[str, str]] = []
    seen: set[str] = set()
    for score, sentence, chunk_id in candidates:
        if score == 0 or sentence in seen:
            continue
        picked.append((sentence, chunk_id))
        seen.add(sentence)
        if len(picked) == 3:
            break

    if not picked:
        return Answer(
            text="I could not find an answer to that question in the documents.",
            sources=results,
        )

    text = " ".join(f"{sentence} [{chunk_id}]" for sentence, chunk_id in picked)
    citations = sorted({chunk_id for _, chunk_id in picked})
    return Answer(text=text, citations=citations, sources=results)


def _openai_answer(question: str, results: list[SearchResult]) -> Answer | None:
    """Use an OpenAI chat model if a key is configured; else return None."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI
    except ImportError:
        return None

    context = "\n\n".join(
        f"[{r.chunk.chunk_id}] {r.chunk.text}" for r in results
    )
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the question using ONLY the context below. "
                    "Cite every claim with its chunk id like [leave_policy#1]. "
                    "If the context does not contain the answer, say so."
                ),
            },
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    text = response.choices[0].message.content or ""
    citations = sorted(set(re.findall(r"\[([\w-]+#\d+)\]", text)))
    return Answer(text=text, citations=citations, sources=results, mode="openai")


def generate_answer(question: str, results: list[SearchResult]) -> Answer:
    if not results:
        return Answer(
            text="I could not find anything relevant in the documents.",
            sources=[],
        )
    return _openai_answer(question, results) or _extractive_answer(question, results)
