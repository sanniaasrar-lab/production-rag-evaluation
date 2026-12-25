"""End-to-end demo: ingest -> retrieve -> answer -> evaluate.

Runs with no API key:  python demo.py
"""

from pathlib import Path

from src.evaluation import evaluate, load_questions, print_report
from src.generation import generate_answer
from src.ingestion import chunk_documents, load_documents
from src.retrieval import HybridRetriever

BASE = Path(__file__).parent


def build_retriever() -> HybridRetriever:
    documents = load_documents(BASE / "data" / "sample_docs")
    chunks = chunk_documents(documents)
    print(f"Loaded {len(documents)} documents -> {len(chunks)} chunks")
    return HybridRetriever(chunks)


def main() -> None:
    retriever = build_retriever()

    print("\n--- Example questions ---")
    for question in [
        "How many days of annual leave do I get?",
        "Can I work from home, and what are the core hours?",
        "What should I do if my laptop is stolen?",
    ]:
        results = retriever.search(question, top_k=4)
        answer = generate_answer(question, results)
        print(f"\nQ: {question}")
        print(f"A: {answer.text}")
        print(f"   citations={answer.citations}  mode={answer.mode}")

    print("\n--- Evaluation on labelled questions ---")
    questions = load_questions(BASE / "data" / "eval_questions.json")
    report = evaluate(retriever, questions)
    print_report(report)


if __name__ == "__main__":
    main()
