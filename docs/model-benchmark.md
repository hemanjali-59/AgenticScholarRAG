
# Local LLM Benchmark

## Objective

Evaluate local language models for ScholarRAG's
resource-constrained inference environment.

## Hardware

- RAM: 16 GB
- GPU: Intel Iris Xe
- Operating system: Windows
- Inference engine: Ollama

## Test Configuration

- Context window: 4096 tokens
- Temperature: 0.1
- Maximum generated tokens: 512
- Thinking mode: Disabled
- Streaming: Disabled

## Test Prompt

Explain semantic search in three short sentences.

## Benchmark Results

| Model | Generated Tokens | Latency | Tokens/sec | Result |
|---|---:|---:|---:|---|
| Qwen3 1.7B | 36 | 9.647s | 9.63 | Pass |
| Qwen3 4B | 275 | 54.038s | 6.40 | Fail |
| Custom Qwen3 4B | 512 | 100.434s | 5.73 | Fail |
| Qwen3 1.7B (repeat) | 36 | 6.932s | 12.81 | Pass |

## Observed Issues

The original Qwen3 4B model exposed reasoning text
despite thinking mode being disabled.

An experimental template modification using the
Qwen3 1.7B template did not resolve the issue.
The modified model produced repetitive reasoning
and exhausted the generation token limit.

## Engineering Decision

Qwen3 1.7B is selected as the initial default model
because it demonstrated lower latency and better
instruction following on the tested prompt.

The 4B model remains experimental.

## Limitations

- Small benchmark sample.
- Only one primary task was evaluated.
- Runtime conditions may affect latency.
- Results do not establish overall model quality.
- Retrieval-grounded generation, tool calling,
  structured output and citation accuracy require
  separate evaluation.
