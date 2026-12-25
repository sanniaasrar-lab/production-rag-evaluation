"""Tests: run with  python -m unittest discover tests  (no API key needed)."""

import unittest
from pathlib import Path

from src.evaluation import evaluate, faithfulness_score, load_questions
from src.generation import generate_answer
from src.ingestion import chunk_documents, load_documents
from src.retrieval import HybridRetriever

BASE = Path(__file__).parent.parent


class TestRagPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.documents = load_documents(BASE / "data" / "sample_docs")
        cls.chunks = chunk_documents(cls.documents)
        cls.retriever = HybridRetriever(cls.chunks)

    def test_documents_and_chunks_loaded(self):
        self.assertEqual(len(self.documents), 4)
        self.assertGreaterEqual(len(self.chunks), 8)

    def test_retrieval_finds_leave_policy(self):
        results = self.retriever.search("How many days of annual leave?", top_k=3)
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.doc_id, "leave_policy")

    def test_answer_has_citations(self):
        results = self.retriever.search("What are the core hours?", top_k=4)
        answer = generate_answer("What are the core hours?", results)
        self.assertTrue(answer.citations)
        self.assertIn("[", answer.text)

    def test_faithfulness_of_grounded_answer_is_high(self):
        score = faithfulness_score(
            "Employees receive 20 days of annual leave.",
            "Employees receive 20 days of paid annual leave per year.",
        )
        self.assertGreater(score, 0.7)

    def test_evaluation_metrics_are_strong(self):
        questions = load_questions(BASE / "data" / "eval_questions.json")
        report = evaluate(self.retriever, questions)
        self.assertEqual(report["num_questions"], len(questions))
        self.assertGreaterEqual(report["hit_rate_at_3"], 0.8)
        self.assertGreater(report["mrr"], 0.5)


if __name__ == "__main__":
    unittest.main()
