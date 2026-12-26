
# ScholarRAG 2.0

### Local-First Agentic Research Intelligence Platform

![Python](https://img.shields.io/badge/Python-3.11-blue)
![React](https://img.shields.io/badge/React-TypeScript-61DAFB)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_AI-purple)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector_Database-red)
![Ollama](https://img.shields.io/badge/Ollama-Local_Inference-black)
![Tests](https://img.shields.io/badge/Regression_Tests-1180_passed-brightgreen)

ScholarRAG is a local-first, agentic Retrieval-Augmented
Generation platform designed for academic research and
document intelligence.

Unlike conventional PDF chatbots, ScholarRAG integrates
structure-aware document ingestion, deterministic
token-aware chunking, persistent vector indexing,
hybrid information retrieval, cross-encoder reranking,
and conditional agent orchestration.

The platform runs locally using open-source models,
without requiring paid LLM APIs.

## Key Engineering Results

| Metric | Observed Result |
|---|---:|
| Automated regression tests | 1,180 passed |
| Agent smoke tests | 5/5 passed |
| Manual frontend validation | 10/10 passed |
| Reranked Recall@5 | 1.0000 |
| Reranked MRR@5 | 0.9167 |
| Reranked nDCG@5 | 0.9385 |
| MRR improvement over hybrid RRF | 61.0% |
| Embedding dimensions | 384 |
| Duplicate verification latency | 176.5 ms |
| Vector persistence verification | Exact match |

Retrieval metrics are preliminary measurements from six
page-level relevance queries on one research paper.
Latency measurements are hardware-dependent and are
not production service-level guarantees.

## Core Features

### Intelligent Document Ingestion

- PDF validation and corruption detection
- SHA-256 document fingerprinting
- Exact duplicate detection
- Academic section hierarchy extraction
- Unicode normalization and text preprocessing
- Sentence-aware segmentation
- Token-budget-aware chunking
- Controlled contextual overlap
- Deterministic UUID-based chunk identifiers
- Document and chunk integrity validation

### Persistent Knowledge Infrastructure

- Qdrant vector database
- SQLite document registry
- Persistent document lifecycle tracking
- Embedding configuration fingerprints
- Payload schema validation
- Chunk manifest verification
- Idempotent vector indexing
- Verified persistence across ordinary container restarts

### Advanced Information Retrieval

Four configurable retrieval strategies:

1. Dense semantic retrieval
2. BM25 lexical retrieval
3. Hybrid Reciprocal Rank Fusion
4. Hybrid retrieval with cross-encoder reranking

Document-level filtering enables scoped research queries.

### Agentic Research Workflow

The LangGraph workflow supports:

- Evidence retrieval
- Cross-encoder relevance assessment
- Conditional query rewriting
- Bounded retrieval retries
- Evidence-conditioned answer generation
- Insufficient-evidence abstention
- Citation identifier validation
- Execution tracing and latency reporting

### Research Workspace

- React and TypeScript frontend
- Drag-and-drop PDF ingestion
- Multi-document library
- Document-scoped questions
- Expandable source excerpts
- Original PDF page navigation
- Agent execution traces
- Interactive retrieval laboratory
- Historical retrieval benchmark dashboard

## System Architecture

```mermaid
flowchart TD
    UI[React Research Workspace]
    API[FastAPI REST API]

    UI --> API

    API --> ING[Document Ingestion Pipeline]
    ING --> VAL[PDF Validation and SHA-256]
    VAL --> PRE[Text Preprocessing]
    PRE --> SEC[Academic Section Detection]
    SEC --> CHK[Token-Aware Chunking]
    CHK --> EMB[BGE Embeddings]
    EMB --> QD[(Qdrant)]

    ING --> REG[(SQLite Registry)]

    API --> AG[LangGraph Research Agent]
    AG --> DENSE[Dense Retrieval]
    AG --> BM25[BM25 Retrieval]

    QD --> DENSE
    QD --> BM25
    REG --> AG

    DENSE --> RRF[Reciprocal Rank Fusion]
    BM25 --> RRF

    RRF --> CE[Cross-Encoder Reranking]
    CE --> GATE{Evidence Relevance}

    GATE -->|Sufficient| LLM[Ollama Qwen3]
    GATE -->|Retry Available| RW[Query Rewrite]
    RW --> AG
    GATE -->|Insufficient| AB[Abstain]

    LLM --> CV[Citation ID Validation]
    CV --> RES[Answer and Execution Trace]
    AB --> RES
    RES --> API
```

## Retrieval Benchmark

| Strategy | Recall@5 | MRR@5 | nDCG@5 | Mean Latency |
|---|---:|---:|---:|---:|
| Dense | 0.6667 | 0.5833 | 0.6052 | 121.45 ms |
| BM25 | 0.8333 | 0.7083 | 0.7384 | 61.58 ms |
| Hybrid RRF | 1.0000 | 0.5694 | 0.6769 | 152.36 ms |
| Hybrid + Cross-Encoder | 1.0000 | 0.9167 | 0.9385 | 1083.86 ms |

Hybrid retrieval improved evidence coverage, while
cross-encoder reranking improved the ordering of
relevant results at the cost of additional computation.

See [BENCHMARKS.md](BENCHMARKS.md) for methodology
and limitations.

## Technology Stack

| Layer | Technology |
|---|---|
| Frontend | React, TypeScript, Vite |
| Backend | Python, FastAPI, Pydantic |
| Agent orchestration | LangGraph |
| Generation | Ollama, Qwen3 1.7B |
| Embeddings | BAAI/bge-small-en-v1.5 |
| Reranking | MS MARCO MiniLM-L6-v2 |
| Vector storage | Qdrant |
| Metadata storage | SQLite |
| Lexical retrieval | BM25 |
| Rank fusion | RRF |
| PDF processing | PyMuPDF |
| ML framework | PyTorch, Sentence Transformers |
| Testing | Pytest, ESLint |
| Infrastructure | Docker |

## Repository Structure

```text
ScholarRAG-2.0/
├── backend/
│   ├── agent/
│   ├── api/
│   ├── core/
│   ├── indexing/
│   ├── ingestion/
│   ├── registry/
│   ├── retrieval/
│   ├── services/
│   ├── document_service.py
│   └── main.py
├── frontend/
│   ├── src/
│   └── package.json
├── evaluation/
├── tests/
├── docs/
├── requirements.txt
├── constraints.txt
├── .env.example
├── ARCHITECTURE.md
├── BENCHMARKS.md
└── README.md
```

## Getting Started

See the complete
[Installation Guide](docs/installation.md).

The application uses four local services:

| Service | Address |
|---|---|
| React frontend | http://127.0.0.1:5173 |
| FastAPI backend | http://127.0.0.1:8000 |
| Swagger documentation | http://127.0.0.1:8000/docs |
| Qdrant | http://127.0.0.1:6333 |
| Ollama | http://127.0.0.1:11434 |

## API Reference

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health/live | Process liveness |
| GET | /health/ready | Dependency readiness |
| GET | /api/v1/models | Available local models |
| POST | /api/v1/documents/upload | Upload and index PDF |
| GET | /api/v1/documents | List documents |
| GET | /api/v1/documents/{id} | Document metadata |
| GET | /api/v1/documents/{id}/pdf | Original PDF |
| POST | /api/v1/search | Retrieve ranked evidence |
| POST | /api/v1/chat | Agent-generated answer |
| GET | /api/v1/stats | System statistics |

### Example Chat Request

```json
{
  "question": "What methodology does the paper use?",
  "document_ids": null
}
```

The response contains the generated answer, source
citations, retrieval attempts, execution trace,
citation validation status, and elapsed time.

## Testing

```bash
python -m pytest -q
python -m pip check
```

Frontend:

```bash
cd frontend
npm run lint
npm run build
```

The regression suite covers document processing,
embedding validation, indexing, storage compatibility,
registry operations, and document integrity.

Additional retrieval benchmarks and agent smoke
tests are available in the evaluation directory.

## Engineering Trade-offs

ScholarRAG prioritizes local execution, reproducibility,
traceability, and manageable resource consumption.

- Small local generation model for CPU inference
- Cross-encoder reranking for improved ranking quality
- Query-time BM25 for simplicity
- SQLite for lightweight persistent metadata
- Bounded agent retries to control inference cost
- Deterministic relevance gating instead of an
  additional LLM grading call

## Current Limitations

- Preliminary evaluation on a small research corpus
- Citation ID validation does not prove semantic
  entailment or factual correctness
- No OCR support for scanned image-only PDFs
- No automatic recovery of interrupted indexing jobs
- No distributed ingestion or multi-tenant isolation
- Non-streaming generation
- Independent questions rather than conversational memory
- Chat history is not persisted
- CPU inference latency varies by workload
- Intended for local use, not public production deployment

## Future Work

- Larger labeled retrieval evaluation datasets
- Semantic citation entailment verification
- Persistent lexical indexing
- Automated indexing recovery
- Streaming answer generation
- Multi-turn research conversations
- Document comparison and structured synthesis
- Continuous evaluation and observability

## Author

**Hemanjali Thotakura**

B.Tech, Computer Science and Engineering (AI/ML)

GitHub: https://github.com/hemanjali-59

LinkedIn: https://www.linkedin.com/in/hemanjali-thotakura

Built as an applied AI engineering project exploring
information retrieval, local LLM inference, agentic
workflows, and reliable knowledge infrastructure.
