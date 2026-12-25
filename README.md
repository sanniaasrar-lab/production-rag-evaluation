# Production RAG System with Evaluation

A Retrieval-Augmented Generation (RAG) system that does not just *demo* well — it is **measured**. Every answer cites its source chunks, and a labelled evaluation set scores retrieval quality (Hit Rate@k, MRR) and answer faithfulness, the same way production AI teams decide whether a RAG system is safe to ship.

The system runs **fully offline with no API key**. If an `OPENAI_API_KEY` is provided through the environment, answer generation can optionally switch to an OpenAI chat model with a strict cite-your-sources prompt.

## The problem

Companies have knowledge locked in documents — policies, manuals, support articles. A plain LLM cannot answer questions about private documents and may hallucinate. RAG fixes this by retrieving the relevant passages first and answering only from them. But a RAG demo is not a product: without evaluation you cannot know whether retrieval finds the right document, or whether answers stay grounded in the context. This project builds the full loop: **ingest → chunk → hybrid retrieve → cited answer → evaluate**.

## Architecture

```mermaid
flowchart LR
    A[Documents<br/>data/sample_docs] --> B[Chunking<br/>sentence-aware, overlapping]
    B --> C[Hybrid Retriever]
    C --> C1[BM25<br/>keyword search]
    C --> C2[TF-IDF vectors<br/>cosine similarity]
    C1 --> D[Merged ranking]
    C2 --> D
    D --> E[Answer generation<br/>extractive or OpenAI]
    E --> F[Answer + citations<br/>e.g. leave_policy#0]
    D --> G[Evaluation]
    F --> G
    G --> H[Hit Rate@k · MRR · Faithfulness]
```

**Why hybrid retrieval?** BM25 keyword search is exact — it finds rare words, names, and numbers. Vector search finds meaning — "days off" can match "annual leave". Production systems combine both; this project implements BM25 from scratch and merges it with TF-IDF cosine similarity (scikit-learn), so it needs no API key. The retriever interface is deliberately small, so the vector side can later be swapped for OpenAI embeddings + FAISS without touching the rest of the pipeline.

## Features

- **Ingestion & chunking** — loads Markdown/text documents, splits them into overlapping, sentence-aware chunks so answers are never cut in half.
- **Hybrid search** — BM25 (implemented from scratch) + TF-IDF vector similarity, merged into one ranking with per-source score breakdowns.
- **Cited answers** — every answer carries citations like `[leave_policy#0]` pointing at the exact chunk used. Default extractive mode cannot hallucinate; optional OpenAI mode uses a grounded, cite-every-claim prompt.
- **Evaluation module** — Hit Rate@1/3/5, Mean Reciprocal Rank (MRR), and a faithfulness/groundedness heuristic (share of answer content words supported by retrieved context). Designed to mirror RAGAS concepts; RAGAS can be plugged in for LLM-judged scoring.
- **Flask web app** — chat page showing the answer, citations, and retrieved sources with scores, plus an evaluation dashboard.
- **Sample knowledge base** — 4 fictional company policy documents (NovaTech) and 13 labelled evaluation questions, so the whole pipeline runs out of the box.
- **Tests** — unit tests covering ingestion, retrieval, citations, faithfulness, and evaluation thresholds.
- **Colab notebook** — `production_rag_evaluation.ipynb` walks through the same pipeline step by step.

## Evaluation results

Measured on the included labelled set (13 questions over 4 documents, 11 chunks), running fully offline in extractive mode:

| Metric | Score |
|---|---|
| Hit Rate@1 | **0.923** |
| Hit Rate@3 | **1.000** |
| Hit Rate@5 | **1.000** |
| MRR | **0.962** |
| Avg. faithfulness | **0.926** |

Reproduce with `python demo.py`. One question ("How much training cost per year does NovaTech cover?") ranked the expected document second — exactly the kind of failure an evaluation set exists to catch, and a good starting point for tuning chunk size or the BM25/vector weight.

## How to run

```bash
pip install -r requirements.txt

# 1) End-to-end demo + evaluation report (no API key needed)
python demo.py

# 2) Web app: chat page + evaluation dashboard
python app.py
# open http://127.0.0.1:5000  and  http://127.0.0.1:5000/evaluation

# 3) Tests
python -m unittest discover tests
```

Optional LLM answers: copy `.env.example` to `.env`, set `OPENAI_API_KEY`, run `pip install openai`, and export the variable in your shell. Never commit a real key to Git.

## Project structure

```
production-rag-evaluation/
├── app.py                        # Flask chat page + evaluation dashboard
├── demo.py                       # CLI demo + evaluation report
├── production_rag_evaluation.ipynb   # Google Colab walkthrough
├── requirements.txt
├── .env.example
├── data/
│   ├── sample_docs/              # 4 sample policy documents
│   └── eval_questions.json       # 13 labelled evaluation questions
├── src/
│   ├── ingestion.py              # loading + overlapping chunking
│   ├── retrieval.py              # BM25 + TF-IDF hybrid retriever
│   ├── generation.py             # cited answers (extractive / OpenAI)
│   └── evaluation.py             # Hit Rate@k, MRR, faithfulness
└── tests/
    └── test_rag.py
```

## Tech stack

Python · Flask · scikit-learn (TF-IDF) · NumPy · BM25 implemented from scratch · optional OpenAI API · Google Colab

## What I learned

- Why production RAG uses **hybrid retrieval**: keyword search and vector search fail in different ways, and merging them is more robust than either alone.
- How **chunk size and overlap** directly change retrieval quality — and how an evaluation set makes that visible instead of guesswork.
- How to **measure** a RAG system: Hit Rate@k and MRR for retrieval, faithfulness for groundedness, mirroring the concepts behind RAGAS.
- Why **citations** matter for trust: users and reviewers can verify every claim against its source chunk.
- How to design for **no-key operation** with an optional LLM upgrade path, and to keep secrets in environment variables, never in code.

## Future work

- Swap TF-IDF for OpenAI embeddings + FAISS behind the same retriever interface.
- Add RAGAS LLM-judged faithfulness and answer-relevancy scoring.
- Cross-encoder re-ranking of the top retrieved chunks.
- Ingest PDFs and web pages; add a larger, harder evaluation set.
