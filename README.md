
# ScholarRAG 2.0

A local-first agentic Retrieval-Augmented Generation
system designed for academic research and intelligent
document analysis.

## Project Objectives

- Privacy-focused local inference
- Intelligent research paper processing
- Hybrid semantic and lexical retrieval
- Evidence-grounded answer generation
- Page-level source citations
- Agentic research workflows
- Systematic retrieval and generation evaluation
- Resource-efficient execution

## Current Implementation

- FastAPI backend
- Centralized environment configuration
- Qdrant vector database integration
- Ollama local inference integration
- LLM performance benchmarking
- Response truncation detection
- Liveness and readiness endpoints
- Dependency failure handling
- Automated API regression tests

## Planned Architecture

- PyMuPDF for PDF processing
- BGE embeddings for semantic retrieval
- BM25 for lexical retrieval
- Reciprocal Rank Fusion
- Cross-encoder reranking
- LangGraph for agent orchestration
- React and TypeScript frontend
- SQLite for application metadata

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| Backend | FastAPI |
| Vector Database | Qdrant |
| LLM Runtime | Ollama |
| Default LLM | Qwen3 1.7B |
| Testing | Pytest |
| Infrastructure | Docker |
| Version Control | Git |

## Local Setup

Create a Python virtual environment:

    py -3.11 -m venv .venv

Activate the environment on Windows CMD:

    .venv\Scripts\activate

Install dependencies:

    python -m pip install -r requirements.txt

Create the environment configuration:

    copy .env.example .env

Start Qdrant and Ollama before running the backend.

Download the default model if required:

    ollama pull qwen3:1.7b

Start the API server:

    python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Application information |
| GET | /health/live | Liveness check |
| GET | /health/ready | Dependency readiness |
| GET | /api/v1/models | Available local models |
| GET | /docs | Swagger documentation |
| GET | /redoc | API reference |

## Running Tests

    python -m pytest -v

## Model Evaluation

See [Local LLM Benchmark](docs/model-benchmark.md)
for model selection experiments and observed limitations.

## Development Status

Under active development.

The backend foundation is implemented.
Document ingestion, retrieval, agent orchestration
and frontend development are upcoming.
