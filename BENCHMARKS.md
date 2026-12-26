
# ScholarRAG — Experimental Evaluation

## 1. Experimental Environment

| Component | Configuration |
|---|---|
| Operating system | Windows |
| RAM | Approximately 16 GB |
| GPU acceleration | Not used |
| Python | 3.11.9 |
| Embedding model | BGE-small-en-v1.5 |
| Generation model | Qwen3 1.7B |
| Vector database | Qdrant |
| Reranker | MS MARCO MiniLM-L6-v2 |

All results are local experimental measurements.

## 2. Document Processing

The sample research document contained six pages.

| Metric | Result |
|---|---:|
| Preprocessed words | 3,640 |
| Original chunk tokens | 5,795 |
| Final chunk tokens | 5,808 |
| Generated chunks | 39 |
| Maximum chunk length | 429 tokens |
| Page coverage | 100% |
| Oversized chunks | 0 |
| Deterministic chunk identifiers | Passed |
| Word preservation | Passed |

## 3. Chunking Configuration Experiments

| Configuration | Chunks | Mean Tokens | Overlap |
|---|---:|---:|---:|
| 384/448/64 | 39 | 148.92 | 0.2243% |
| 128/192/32 | 59 | 106.37 | 8.30% |
| 256/320/48 | 41 | 143.22 | 1.33% |
| 384/448/0 | 39 | 148.59 | 0% |

Configurations represent target size, maximum size,
and target overlap.

The baseline was retained to limit fragmentation
and redundant tokens while preserving academic
section structure.

These measurements do not establish that the
baseline is globally optimal for retrieval.

## 4. Embedding Validation

The embedding validation experiment passed all
17 implemented checks.

| Property | Result |
|---|---|
| Shape | 39 x 384 |
| Data type | Float32 |
| L2 normalization | Passed |
| Repeatability | Exact match in observed run |
| Token-limit enforcement | Passed |
| Invalid input rejection | Passed |

Manual transformer inference was also compared
against Sentence Transformers output.

Maximum observed absolute difference: 2.98e-8.

## 5. Retrieval Evaluation

### Dataset

Six manually defined research questions evaluated
against one six-page academic paper.

Relevance judgments were defined at page level.

Retrieved chunks were deduplicated by page while
preserving ranking order before metric calculation.

### Results

| Strategy | Recall@5 | MRR@5 | nDCG@5 | Mean Latency |
|---|---:|---:|---:|---:|
| Dense | 0.6667 | 0.5833 | 0.6052 | 121.45 ms |
| BM25 | 0.8333 | 0.7083 | 0.7384 | 61.58 ms |
| Hybrid RRF | 1.0000 | 0.5694 | 0.6769 | 152.36 ms |
| Cross-Encoder | 1.0000 | 0.9167 | 0.9385 | 1083.86 ms |

### Interpretation

Hybrid retrieval improved Recall@5 from 0.6667
for dense retrieval to 1.0000.

Cross-encoder reranking preserved recall while
improving MRR@5 from 0.5694 to 0.9167.

Relative MRR improvement:

(0.9167 - 0.5694) / 0.5694 = approximately 61.0%.

The improvement comes with additional reranking
latency. BM25 remained the fastest evaluated
retrieval strategy.

## 6. Qdrant Connection Optimization

A local connection benchmark compared localhost
with the explicit IPv4 loopback address.

| Address | Approximate Mean Latency |
|---|---:|
| localhost | 2065.90 ms |
| 127.0.0.1 | 14.52 ms |

An IPv6 resolution or fallback delay was suspected,
but its exact causal contribution was not isolated.

The application configuration was updated to use
the explicit IPv4 loopback address.

Observed document reindexing time:

- Before: 32.47 seconds
- After: 8.33 seconds

This represents an approximately 74% reduction
between the two observed runs.

## 7. Persistence Validation

The same 39 vector points were inspected before
reindexing, after reindexing, and after an ordinary
Qdrant container restart.

| Property | Result |
|---|---|
| Point count | 39 |
| Duplicate point growth | 0 |
| Vector maximum difference | 0 |
| Payload checksum equality | Passed |
| Snapshot checksum equality | Passed |

This verifies the observed restart and reindexing
scenario, not arbitrary crash or power-loss recovery.

## 8. Agent Evaluation

Five smoke-test questions were evaluated.

| Test Category | Observed Status |
|---|---|
| Machine learning methodology | Answered |
| Class imbalance | Answered |
| Unrelated historical question | Abstained |
| Nutrient recommendations | Answered |
| Future research directions | Answered |

All five smoke tests passed their implemented
status and citation identifier checks.

The four answered questions had a mean latency
of approximately 13.01 seconds in that run.

These checks do not constitute a comprehensive
factual accuracy or hallucination evaluation.

## 9. API and Frontend Validation

| Check | Result |
|---|---|
| Backend regression suite | 1,180 passed |
| Dependency compatibility | Passed |
| Frontend ESLint | Passed |
| TypeScript production build | Passed |
| Manual frontend checklist | 10/10 passed |
| Duplicate verification | 176.5 ms |
| Reranked search API example | 1213.95 ms |
| Chat API example | 23.09 seconds |

The frontend build completed in 455 ms in the
observed environment.

The JavaScript bundle was approximately 112.13 KB
after gzip compression.

## 10. Evaluation Limitations

- Small, single-document retrieval benchmark
- Provisional page-level relevance judgments
- No independent held-out evaluation corpus
- No statistical significance analysis
- Hardware-dependent latency measurements
- Relevance gating thresholds are heuristic
- Citation ID validity is not semantic correctness
- Existing regression tests do not comprehensively
  cover every newly introduced agent and API path

The reported results are preliminary engineering
evidence rather than generalized research claims.

## 11. Reproduction

Evaluation scripts are available in evaluation/.

For the original benchmark, the sample document
must be supplied locally and indexed.

The original research PDF and generated evaluation
data are intentionally excluded from Git.

A different document requires corresponding
relevance judgments and benchmark configuration.
