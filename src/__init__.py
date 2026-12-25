"""Production RAG System with Evaluation.

A small, dependency-light Retrieval-Augmented Generation (RAG) pipeline:

    documents -> chunking -> hybrid retrieval (BM25 + TF-IDF vectors)
              -> cited answer generation -> evaluation report

It runs fully offline with no API key. If OPENAI_API_KEY is set in the
environment, answer generation can optionally use an OpenAI chat model.
"""

from .ingestion import Chunk, Document, chunk_documents, load_documents
from .retrieval import HybridRetriever, SearchResult
from .generation import Answer, generate_answer
from .evaluation import evaluate, faithfulness_score

__all__ = [
    "Chunk",
    "Document",
    "chunk_documents",
    "load_documents",
    "HybridRetriever",
    "SearchResult",
    "Answer",
    "generate_answer",
    "evaluate",
    "faithfulness_score",
]
