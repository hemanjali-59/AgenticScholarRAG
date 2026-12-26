
# ScholarRAG — System Architecture

## 1. Design Objectives

ScholarRAG is designed around five engineering objectives:

- Local-first execution without paid inference APIs
- Reproducible document processing
- Persistent and verifiable knowledge storage
- High-quality information retrieval
- Observable, evidence-conditioned generation

## 2. Document Ingestion Pipeline

```mermaid
flowchart LR
    A[PDF] --> B[Validation]
    B --> C[SHA-256]
    C --> D[Duplicate Detection]
    D --> E[Parsing]
    E --> F[Preprocessing]
    F --> G[Section Detection]
    G --> H[Segmentation]
    H --> I[Token-Aware Chunking]
    I --> J[Chunk Finalization]
    J --> K[Integrity Validation]
    K --> L[Embedding]
    L --> M[Vector Indexing]
    M --> N[Manifest Verification]
```

### Chunking Configuration

| Parameter | Value |
|---|---:|
| Target chunk size | 384 tokens |
| Maximum chunk size | 448 tokens |
| Target overlap | 64 tokens |
| Embedding model context | 512 tokens |

Chunking respects academic section boundaries and
sentence structure where possible.

Actual overlap depends on available space and
structural boundaries. Reference sections do not
receive contextual overlap.

Chunk identifiers are generated deterministically
using UUIDv5 and canonical chunk metadata.

## 3. Embedding Architecture

Model: BAAI/bge-small-en-v1.5

- Transformer-based encoder
- 384-dimensional dense representations
- CLS pooling
- L2 normalization
- Float32 embeddings
- CPU inference
- Explicit token-limit validation
- Query-specific retrieval instruction

The embedding service validates dimensionality,
finite numerical values, vector norms, and model
compatibility before vectors are indexed.

## 4. Knowledge Storage

Qdrant stores vectors and structured chunk payloads.

SQLite stores:

- Document identity
- Processing configuration fingerprint
- Lifecycle status
- Indexing attempts
- Chunk manifests
- Document events

```mermaid
stateDiagram-v2
    [*] --> Pending
    Pending --> Indexing
    Indexing --> Indexed
    Indexing --> Failed
```

An indexed document becomes eligible for retrieval.

The storage layer performs explicit write and manifest
verification. SQLite and Qdrant do not participate
in a shared atomic transaction.

Automatic interrupted-job recovery is outside the
current release scope.

## 5. Retrieval Architecture

### Dense Retrieval

For normalized vectors q and d, cosine similarity is:

$$
s(q,d) = \frac{q \cdot d}{\|q\|\|d\|}
$$

Dense retrieval captures semantic relationships
between questions and document passages.

### Sparse Retrieval

BM25 ranks passages using lexical term relevance.

$$
BM25(q,d) =
\sum_{t \in q}
IDF(t)
\frac{f(t,d)(k_1+1)}
{f(t,d)+k_1(1-b+b|d|/avgdl)}
$$

The current implementation builds a BM25 corpus
from eligible document chunks at query time.

### Reciprocal Rank Fusion

Dense and sparse results are combined using:

$$
RRF(d) = \sum_{r \in R}\frac{1}{k+rank_r(d)}
$$

The fusion constant is k = 60.

RRF combines rankings without requiring dense and
sparse scores to share the same numerical scale.

### Cross-Encoder Reranking

Model: cross-encoder/ms-marco-MiniLM-L6-v2

The reranker jointly processes each question and
candidate passage to produce a relevance score.

These scores are logits, not calibrated probabilities.

Reranking improves result ordering but adds CPU
inference latency.

## 6. Agent Orchestration

```mermaid
flowchart TD
    START([Question]) --> RET[Retrieve and Rerank]
    RET --> GRADE{Evidence Relevance Gate}

    GRADE -->|Sufficient| GEN[Generate Answer]
    GRADE -->|Insufficient and retry available| REWRITE[Rewrite Query]
    REWRITE --> RET

    GRADE -->|Insufficient after retries| ABSTAIN[Insufficient Evidence]

    GEN --> VALIDATE{Validate Citation IDs}
    VALIDATE -->|Valid| ANSWER[Return Answer and Sources]
    VALIDATE -->|Invalid| FAIL[Safe Validation Failure]

    ANSWER --> END([End])
    ABSTAIN --> END
    FAIL --> END
```

### Agent State

The workflow maintains:

- Original question
- Current retrieval query
- Selected document identifiers
- Retrieved evidence
- Retrieval attempt count
- Evidence sufficiency decision
- Generated answer
- Source citations
- Execution trace

### Evidence Gating

The current relevance threshold is -2.0.

A score of at least 0.0 is classified as strong
relevance.

These thresholds are provisional heuristics, not
calibrated answerability estimates.

### Bounded Execution

The agent performs at most two retrieval attempts.

When evidence is insufficient, the agent can rewrite
the query using deterministic keyword extraction.

### Citation Validation

Generated citation identifiers are checked against
the evidence supplied to the generation model.

Invalid identifiers trigger a validation failure.

Identifier validation does not establish that every
claim is semantically supported by its cited passage.

## 7. Local Generation

Default model: Qwen3 1.7B

- Ollama inference runtime
- CPU-oriented configuration
- Temperature: 0.1
- Context window: 4096
- Bounded output generation
- Evidence-conditioned prompting
- Non-streaming responses

Qwen3 4B was investigated experimentally but is
not used as an automatic production fallback.

## 8. Observability

Agent responses expose structured execution events:

- Retrieval and reranking
- Evidence assessment
- Query rewriting, when applicable
- Answer generation
- Citation validation

Each event contains elapsed time and diagnostic
metadata.

The frontend displays these events through an
expandable execution trace.

## 9. Failure Handling

The application handles:

- Invalid and unsupported PDF uploads
- Empty or non-extractable documents
- Duplicate documents
- Incompatible embedding configuration
- Invalid vector dimensions
- Index verification failures
- Unavailable dependencies
- Invalid API requests
- Concurrent chat request rejection
- Insufficient evidence
- Invalid generated citation identifiers

## 10. Deployment Boundary

This release is intended for single-user local execution.

It does not provide authentication, authorization,
distributed locking, public deployment hardening,
or comprehensive automated crash recovery.
