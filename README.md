# Foundry-Local-RAG

A local, offline Retrieval-Augmented Generation (RAG) document Q&A pipeline built with the Microsoft Foundry Local SDK, SQLite, and Streamlit. Both document embeddings (`qwen3-embedding-0.6b`) and chat generation (`phi-4-mini`) run on-device via ONNX Runtime without cloud API dependencies.

## Architecture

```text
  Documents (.txt / .pdf)
           |
           v
      ingest.py
  - Sentence-boundary chunking (150 words, 30-word overlap)
  - Batch embedding via qwen3-embedding-0.6b (1024-dim, batch=16)
           |
           v
  SQLite (db/knowledge_base.db)
  - Table: chunks(id, source, chunk_index, text, embedding JSON)
           |
           v
    rag_pipeline.py
  - Pure-Python cosine similarity + filename boost (+0.20)
  - Similarity threshold filter (>= 0.38, top_k=3)
  - Dual system prompt routing (SYSTEM_PROMPT_RAG vs SYSTEM_PROMPT_CHAT)
  - Stream guardrails (<think> stripping, prompt-bleed detection)
           |
           v
  phi-4-mini (ONNX Runtime: CUDA > DirectML/GPU > CPU fallback)
           |
           v
       app.py (Streamlit)
  - Thread-safe ScriptRunContext model-loading progress bar
  - Rolling chat history window (last 6 messages / 3 turns)
  - Expandable source citations with relevance scores
```

## Key Design Decisions

- **Sentence-Boundary Sliding Window (`ingest.py`):** Splits text on sentence boundaries (`(?<=[.!?])\s+`) before packing chunks up to `CHUNK_SIZE = 150` words with `CHUNK_OVERLAP = 30` words so sentences are not cut mid-word.
- **Zero-Extension SQLite Vector Store:** Stores 1024-dimensional embedding vectors as JSON arrays in SQLite (`chunks` table) and computes cosine similarity in pure Python (`math.sqrt`), avoiding native vector-extension build dependencies on Windows.
- **Hybrid Filename Boost & Thresholding (`rag_pipeline.py`):** Adds a `+0.20` score boost when the query mentions the document filename and filters chunks below `SIMILARITY_THRESHOLD = 0.38`. When no chunks pass, the pipeline drops all RAG instructions and routes to `SYSTEM_PROMPT_CHAT`.
- **Hardware Variant Selection & Guardrails:** Selects CUDA variants first (`Phi-4-mini-instruct-cuda-gpu:5`), registers ONNX Execution Providers (`download_and_register_eps()`), enforces deterministic generation (`temperature=0.1`, `max_tokens=512`), omits `frequency_penalty=0.0` to avoid an ONNX empty-stream bug, and strips `<think>...</think>` blocks or leaked prompt phrases in `_safe_stream()`.

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| Local Inference Runtime | Microsoft Foundry Local SDK (`foundry-local-sdk-winml`, ONNX Runtime) |
| Chat LLM | `phi-4-mini` (3.8B parameters) |
| Embedding Model | `qwen3-embedding-0.6b` (1024-dim vectors) |
| Vector Storage | SQLite 3 (`sqlite3` + JSON-serialized float vectors) |
| PDF Extraction | `PyPDF2` (optional) |
| UI | Streamlit (`app.py`) |

## Setup and Run

1. Install dependencies in a virtual environment:
```bash
pip install -r requirements.txt
```

2. Ingest the sample knowledge base (`data/sample_docs/`) into SQLite and launch the UI:
```bash
python ingest.py
streamlit run app.py
```

To run the offline unit tests and reproducible retrieval benchmark (no Foundry Local daemon required):
```bash
pytest -v
python eval_retrieval.py
```
Pass `--live` to `eval_retrieval.py` to run the same evaluation queries against `qwen3-embedding-0.6b` when `foundry_local_sdk` is installed.

## Verification and Benchmarks

### 1. Unit Tests (`pytest -v`)

**6/6 unit tests passing** in `tests/test_pipeline.py`, verifying sentence-boundary sliding-window chunking, cosine similarity edge cases, dual-prompt RAG/chat routing, `<think>` tag stripping, and prompt-bleed termination.

### 2. Reproducible Offline Retrieval Harness (`python eval_retrieval.py`)

Measured locally on the 7 technical reference documents in `data/sample_docs/` (`2,133` words -> `21` chunks using `CHUNK_SIZE=150`, `CHUNK_OVERLAP=30`):

| Metric | Measured Value |
|---|---|
| Mode | `offline-tfidf` (deterministic L2-normalized TF-IDF, `2,880` dims) |
| Chunking Latency | `0.84 ms` (`21` chunks from `7` `.txt` files) |
| SQLite Write + Commit | `79.82 ms` (`416.0 KB` database) |
| Avg SQLite Query Scan (`1024`-dim, `N=21` chunks) | `8.87 ms` (matches `qwen3-embedding-0.6b` vector size; linear Python scan) |
| In-Corpus Retrieval Accuracy (Offline TF-IDF) | `9/9` Top-1 (`100.0%`), `9/9` Top-3 (`100.0%`) |
| Out-of-Corpus Rejection (Offline TF-IDF) | `2/2` rejected below `0.15` threshold |
| Live ONNX / LLM Mode | Requires local `foundry_local_sdk` installation (`python eval_retrieval.py --live`) |

### 3. Historical Live ONNX + CUDA Stabilization Harness (2026-09-29)

From prior live execution logs with `foundry-local-sdk-winml` on a 3-document / 7-chunk knowledge base (`foundry_local.txt`, `prompt_engineering.txt`, `rag_overview.txt`):
- Registered ONNX Execution Providers: `CUDAExecutionProvider`, `WebGpuExecutionProvider`, `NvTensorRTRTXExecutionProvider` (`25,103 ms`–`37,650 ms` cold bootstrap); chat model variant `Phi-4-mini-instruct-cuda-gpu:5`.
- Passed `7/8` end-to-end checks, including English RAG (`0.673`–`0.694`), cross-lingual Turkish retrieval (`"RAG nedir?"` -> `rag_overview.txt` at `0.508`), out-of-domain chat fallback, and multi-turn conversation; `1/8` failed on a casual greeting (`"Hello, how are you?"` matched `prompt_engineering.txt` at `0.505` > `0.38` threshold).
