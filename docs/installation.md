
# Local Installation Guide

## Prerequisites

- Python 3.11
- Node.js compatible with the installed Vite version
- Git
- Docker Desktop
- Ollama
- Recommended: 16 GB RAM
- Internet access for initial dependency and model downloads

The application was developed on Windows using
CPU inference.

## 1. Clone the Repository

```cmd
git clone https://github.com/hemanjali-59/AgenticScholarRAG.git
cd AgenticScholarRAG
```

## 2. Python Environment

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

Install the CPU version of PyTorch:

```cmd
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining dependencies:

```cmd
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip check
```

## 3. Environment Configuration

```cmd
copy .env.example .env
```

Verify the following settings in .env:

```env
QDRANT_URL=http://127.0.0.1:6333
QDRANT_COLLECTION=scholar_documents
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=qwen3:1.7b
```

For first-time embedding model downloads, ensure
the embedding and tokenizer local-files-only
settings permit downloading.

After models have been cached, offline loading
can be enabled.

## 4. Start Qdrant

Open Docker Desktop and ensure Docker is running.

If Docker CLI is available:

```cmd
docker run -d --name scholar-qdrant -p 127.0.0.1:6333:6333 -p 127.0.0.1:6334:6334 -v scholar_rag_storage:/qdrant/storage qdrant/qdrant:v1.21.0
```

Alternatively, create the equivalent container
using Docker Desktop.

For an existing container:

```cmd
docker start scholar-qdrant
```

Verify:

```cmd
curl http://127.0.0.1:6333/collections
```

## 5. Configure Ollama

Install Ollama from:

https://ollama.com/download

Download the default model:

```cmd
ollama pull qwen3:1.7b
ollama list
```

Ensure the Ollama service is running.

```cmd
curl http://127.0.0.1:11434/api/tags
```

## 6. Download Embedding and Reranking Models

The following commands populate the local
Hugging Face model cache.

```cmd
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5', revision='5c38ec7c405ec4b44b94cc5a9bb96e735b38267a', device='cpu')"
```

```cmd
python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2', device='cpu')"
```

## 7. Start FastAPI

From the project root:

```cmd
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open:

http://127.0.0.1:8000/docs

Verify readiness:

```cmd
curl http://127.0.0.1:8000/health/ready
```

## 8. Start React

Open another terminal.

```cmd
cd frontend
npm ci
copy .env.example .env
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open:

http://127.0.0.1:5173

## 9. Index Your First Document

1. Open the Research Workspace.
2. Upload a text-based academic PDF.
3. Wait for indexing to complete.
4. Verify that the document status is Indexed.
5. Ask a question related to the document.
6. Expand the citations and execution trace.

Initial model loading may increase the latency
of the first request.

## 10. Run Validation

Backend:

```cmd
python -m pytest -q
python -m pip check
```

Frontend:

```cmd
cd frontend
npm run lint
npm run build
```

## 11. Troubleshooting

### Qdrant unavailable

Ensure the Docker container is running and
port 6333 is accessible.

### Ollama unavailable

Ensure Ollama is running and the configured
generation model has been downloaded.

### Model loading failure

Check the model cache, available memory,
and local-files-only configuration.

### PDF has no extractable text

The current release does not implement OCR.
Use a text-based PDF.

### Frontend cannot connect

Check the backend address in frontend/.env
and ensure FastAPI is running on port 8000.

### Duplicate document

Identical PDF bytes are detected using SHA-256.
An already indexed document is verified instead
of being unnecessarily reindexed.

## 12. Local Data

Runtime documents, uploaded PDFs, SQLite databases,
generated evaluation outputs, and environment files
are excluded from Git.

Qdrant data persists in its Docker volume.

Do not delete the volume or local registry unless
you intend to reset the knowledge base.

## Reproducibility Note

The original development environment has been
validated. A completely clean installation on a
second machine has not yet been independently tested.
