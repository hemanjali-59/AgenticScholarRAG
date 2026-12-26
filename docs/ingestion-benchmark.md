
# ScholarRAG — PDF Ingestion Benchmark

## Objective

Evaluate the structural integrity, reproducibility,
token efficiency, and computational performance of
the academic document ingestion pipeline.

## Environment

- Operating system: Windows
- Python: 3.11
- RAM: 16 GB
- Execution: Local CPU
- Tokenizer: BAAI/bge-small-en-v1.5
- Embedding dimensions: 384 (planned)
- Model context capacity: 512 tokens

## Evaluation Document

- Document type: Academic research paper
- Pages: 6
- Preprocessed words: 3,640
- Section-aware segments: 36
- Original chunk content tokens: 5,795

The source PDF is not included in the repository.

## Chunking Experiments

| Configuration | Chunks | Mean tokens | Maximum tokens | Redundancy | Utilization |
|---|---:|---:|---:|---:|---:|
| 128/192/32 | 59 | 106.37 | 191 | 8.3003% | 55.4025% |
| 256/320/48 | 41 | 143.22 | 290 | 1.3287% | 44.7561% |
| 384/448/64 | 39 | 148.92 | 429 | 0.2243% | 33.2418% |
| 384/448/0 | 39 | 148.59 | 429 | 0% | 33.1674% |

Configurations represent target tokens, maximum
tokens, and overlap budget respectively.

## Integrity Results

All four configurations passed the implemented
integrity checks.

- Word sequence preservation: 100%
- Non-whitespace character preservation: 100%
- Non-empty page coverage: 100%
- Oversized chunks: 0
- Unique UUIDv5 chunk identifiers
- Identical repeated chunk outputs
- Embedding token-budget compatibility: 100%

## Provisional Configuration

The selected baseline is 384/448/64.

It generates 39 chunks, with 13 overlap tokens
and 0.2243% token redundancy on the sample paper.

This configuration is provisional and has not yet
been optimized for semantic retrieval accuracy.

## End-to-End Pipeline Performance

| Stage | Time (ms) |
|---|---:|
| Validation | 1.870 |
| Fingerprinting | 6.253 |
| PDF parsing | 30.865 |
| Preprocessing | 5.896 |
| Chunk construction | 241.128 |
| Chunk finalization | 189.667 |
| Integrity validation | 66.680 |
| Total | 542.407 |

The pipeline generated 39 finalized chunks and
5,808 total tokens.

These measurements exclude tokenizer initialization
and JSON export.

## Reproduction

Run the baseline evaluation:

```bash
python -m evaluation.run_chunk_evaluation --pdf path/to/paper.pdf
```

Run the complete test suite:

```bash
python -m pytest -q
```

## Limitations

- Evaluation currently covers one real academic PDF.
- Latency measurements are individual observations.
- OCR and table-aware extraction are not implemented.
- Section detection and hyphenation repair are heuristic.
- Tokenizer revision pinning remains pending.
- Structural integrity does not establish retrieval quality.
- Retrieval metrics will be evaluated after indexing.
- Strict page and section boundaries can produce small chunks.
