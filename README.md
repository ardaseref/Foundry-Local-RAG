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

To run the reproducible offline retrieval and SQLite vector-scan benchmark (no Foundry Local daemon required):
```bash
python eval_retrieval.py
```
Pass `--live` to run the same evaluation queries against `qwen3-embedding-0.6b` when `foundry_local_sdk` is installed.

## Verification and Benchmarks

### 1. Reproducible Retrieval Pipeline Benchmark (`python eval_retrieval.py`)

Measured locally on the 7 sample documents in `data/sample_docs/` (`2,048` words -> `18` chunks using `CHUNK_SIZE=150`, `CHUNK_OVERLAP=30`):

| Metric | Measured Value |
|---|---|
| Mode | `offline-tfidf` (deterministic L2-normalized TF-IDF, `2,777` dims) |
| Chunking Latency | `5.22 ms` (`18` chunks from `7` `.txt` files) |
| SQLite Write + Commit | `45.55 ms` (`356.0 KB` database) |
| Avg SQLite Query Scan (TF-IDF) | `23.14 ms` across `11` queries |
| Avg SQLite Query Scan (`1024`-dim) | `7.02 ms` (matches `qwen3-embedding-0.6b` vector size) |
| In-Corpus Retrieval Accuracy | `9/9` Top-1 (`100.0%`), `9/9` Top-3 (`100.0%`) |
| Out-of-Corpus Rejection | `2/2` rejected below `0.15` threshold |
| Live ONNX / LLM Generation | `[NOT RUN LIVE]` in this environment (`foundry_local_sdk` not installed in system Python) |

### 2. Historical Live ONNX + CUDA Stabilization Harness (2026-09-29)

From prior live execution logs with `foundry-local-sdk-winml` on a 3-document / 7-chunk knowledge base (`foundry_local.txt`, `prompt_engineering.txt`, `rag_overview.txt`):
- Registered ONNX Execution Providers: `CUDAExecutionProvider`, `WebGpuExecutionProvider`, `NvTensorRTRTXExecutionProvider` (`25,103 ms`–`37,650 ms` cold bootstrap); chat model variant `Phi-4-mini-instruct-cuda-gpu:5`.
- Passed `7/8` end-to-end checks, including English RAG (`0.673`–`0.694`), cross-lingual Turkish retrieval (`"RAG nedir?"` -> `rag_overview.txt` at `0.508`), out-of-domain chat fallback, and multi-turn conversation; `1/8` failed on a casual greeting (`"Hello, how are you?"` matched `prompt_engineering.txt` at `0.505` > `0.38` threshold).
