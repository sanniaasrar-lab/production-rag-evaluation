"""Evaluation: the part that makes this a *production* RAG system.

Anyone can demo a chatbot. Production teams measure it:

Retrieval metrics (did we find the right document?)
- Hit Rate@k : fraction of questions where an expected document
               appears in the top-k retrieved chunks.
- MRR        : Mean Reciprocal Rank. If the right document is rank 1,
               score 1.0; rank 2 -> 0.5; rank 3 -> 0.33. Higher is better.

Answer-quality metric (is the answer grounded in the context?)
- Faithfulness heuristic: fraction of the answer's content words that
  also appear in the retrieved context. A low score is a warning sign
  for hallucination. For LLM-judged scoring, plug in RAGAS
  (https://docs.ragas.io) -- the interface here mirrors its concepts.
"""

from __future__ import annotations

import json
from pathlib import Path

from .generation import generate_answer
from .retrieval import HybridRetriever, tokenize


def faithfulness_score(answer_text: str, context_text: str) -> float:
    """Share of answer content words supported by the retrieved context."""
    answer_terms = set(tokenize(answer_text))
    if not answer_terms:
        return 0.0
    context_terms = set(tokenize(context_text))
    return len(answer_terms & context_terms) / len(answer_terms)


def evaluate(
    retriever: HybridRetriever,
    questions: list[dict],
    top_k: int = 5,
) -> dict:
    """Run every labelled question through retrieval + generation.

    Each question dict: {"question": str, "expected_doc": str}
    """
    rows = []
    reciprocal_ranks = []
    hits = {1: 0, 3: 0, 5: 0}
    faithfulness_scores = []

    for item in questions:
        results = retriever.search(item["question"], top_k=top_k)
        ranked_docs = [r.chunk.doc_id for r in results]

        rank = None
        for position, doc_id in enumerate(ranked_docs, start=1):
            if doc_id == item["expected_doc"]:
                rank = position
                break
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        for k in hits:
            if rank and rank <= k:
                hits[k] += 1

        answer = generate_answer(item["question"], results[:4])
        context = " ".join(r.chunk.text for r in results[:4])
        faith = faithfulness_score(answer.text, context)
        faithfulness_scores.append(faith)

        rows.append(
            {
                "question": item["question"],
                "expected_doc": item["expected_doc"],
                "retrieved_docs": ranked_docs,
                "rank_of_expected": rank,
                "faithfulness": round(faith, 3),
                "answer": answer.text,
                "citations": answer.citations,
            }
        )

    n = len(questions)
    return {
        "num_questions": n,
        "hit_rate_at_1": round(hits[1] / n, 3),
        "hit_rate_at_3": round(hits[3] / n, 3),
        "hit_rate_at_5": round(hits[5] / n, 3),
        "mrr": round(sum(reciprocal_ranks) / n, 3),
        "avg_faithfulness": round(sum(faithfulness_scores) / n, 3),
        "rows": rows,
    }


def load_questions(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def print_report(report: dict) -> None:
    print("=" * 64)
    print("EVALUATION REPORT")
    print("=" * 64)
    print(f"Questions evaluated : {report['num_questions']}")
    print(f"Hit Rate@1          : {report['hit_rate_at_1']:.3f}")
    print(f"Hit Rate@3          : {report['hit_rate_at_3']:.3f}")
    print(f"Hit Rate@5          : {report['hit_rate_at_5']:.3f}")
    print(f"MRR                 : {report['mrr']:.3f}")
    print(f"Avg faithfulness    : {report['avg_faithfulness']:.3f}")
    print("-" * 64)
    for row in report["rows"]:
        rank = row["rank_of_expected"] or "miss"
        print(f"[{rank}] {row['question']}")
        print(f"     expected={row['expected_doc']}  "
              f"retrieved={row['retrieved_docs']}  "
              f"faithfulness={row['faithfulness']}")
    print("=" * 64)
