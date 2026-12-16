"""
eval_retrieval.py
Reproducible retrieval & SQLite vector-scan benchmark for Foundry-Local-RAG.

Runs in two modes:
  - Offline mode (default when foundry_local_sdk is not installed): uses the
    exact sentence-boundary chunker (CHUNK_SIZE=150, CHUNK_OVERLAP=30), SQLite
    schema, JSON vector serialization, pure-Python cosine similarity, and
    filename-boost (+0.20) ranking with deterministic L2-normalized TF-IDF vectors,
    plus a synthetic 1024-dim scan latency benchmark matching qwen3-embedding-0.6b.
  - Live mode (--live): uses Microsoft Foundry Local SDK (qwen3-embedding-0.6b)
    when installed and available on the local machine.
"""

import argparse
import json
import math
import re
import sqlite3
import tempfile
import time
from collections import Counter
from pathlib import Path

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DOCS_DIR,
    EMBEDDING_MODEL,
    SIMILARITY_THRESHOLD,
    TOP_K,
)

# Verified qwen3-embedding-0.6b vector dimension from knowledge_base.db
QWEN3_EMBEDDING_DIM = 1024
OFFLINE_SIMILARITY_THRESHOLD = 0.15

EVAL_QUERIES = [
    {
        "query": "Which programming languages does the Foundry Local SDK support?",
        "expected_source": "foundry_local.txt",
        "in_corpus": True,
    },
    {
        "query": "How does Foundry Local use ONNX Runtime and DirectML for hardware acceleration?",
        "expected_source": "foundry_local.txt",
        "in_corpus": True,
    },
    {
        "query": "What are the three core steps of Retrieval-Augmented Generation?",
        "expected_source": "rag_overview.txt",
        "in_corpus": True,
    },
    {
        "query": "What cosine similarity threshold is typical for RAG vector search?",
        "expected_source": "rag_overview.txt",
        "in_corpus": True,
    },
    {
        "query": "What temperature range is recommended for factual RAG prompting?",
        "expected_source": "prompt_engineering.txt",
        "in_corpus": True,
    },
    {
        "query": "How do ONNX Runtime Execution Providers handle CUDA, DirectML, and CPU fallback?",
        "expected_source": "onnx_execution_providers.txt",
        "in_corpus": True,
    },
    {
        "query": "What is the query complexity and scaling path for embedded SQLite vector storage?",
        "expected_source": "sqlite_vector_storage.txt",
        "in_corpus": True,
    },
    {
        "query": "How does INT4 post-training quantization reduce VRAM usage for on-device LLMs?",
        "expected_source": "llm_quantization_edge.txt",
        "in_corpus": True,
    },
    {
        "query": "What core offline retrieval metrics like MRR and out-of-corpus rejection rate are used to evaluate RAG?",
        "expected_source": "rag_evaluation_metrics.txt",
        "in_corpus": True,
    },
    {
        "query": "What is the orbital diameter of the planet Jupiter in kilometers?",
        "expected_source": None,
        "in_corpus": False,
    },
    {
        "query": "Who won the 1998 FIFA World Cup final in Paris?",
        "expected_source": None,
        "in_corpus": False,
    },
]


def chunk_text_exact(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Sentence-boundary chunker matching ingest.py."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    current_chunk = []
    current_length = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        words = sentence.split()
        if current_length + len(words) > chunk_size and current_chunk:
            chunks.append(" ".join(current_chunk))
            overlap_words = current_chunk[-overlap:] if len(current_chunk) > overlap else current_chunk
            current_chunk = overlap_words + words
            current_length = len(current_chunk)
        else:
            current_chunk.extend(words)
            current_length += len(words)

    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Pure-Python cosine similarity matching rag_pipeline.py."""
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    magnitude_a = math.sqrt(sum(a * a for a in vec_a))
    magnitude_b = math.sqrt(sum(b * b for b in vec_b))
    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0
    return dot_product / (magnitude_a * magnitude_b)


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
    return words + bigrams


def build_tfidf_vectorizer(texts: list[str]):
    doc_freq = Counter()
    tokenized_docs = []
    for t in texts:
        toks = tokenize(t)
        tokenized_docs.append(toks)
        for tok in set(toks):
            doc_freq[tok] += 1

    vocab = {tok: idx for idx, tok in enumerate(sorted(doc_freq.keys()))}
    n_docs = len(texts)
    idf = {
        tok: math.log((1 + n_docs) / (1 + freq)) + 1.0
        for tok, freq in doc_freq.items()
    }

    def encode(text: str) -> list[float]:
        vec = [0.0] * len(vocab)
        counts = Counter(tokenize(text))
        for tok, tf in counts.items():
            if tok in vocab:
                vec[vocab[tok]] = (1.0 + math.log(tf)) * idf[tok]
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec

    return encode, len(vocab)


def load_txt_corpus(docs_dir: Path) -> tuple[list[dict], int]:
    docs = []
    total_words = 0
    for path in sorted(docs_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            total_words += len(text.split())
            docs.append({"source": path.name, "text": text})
    return docs, total_words


def write_and_query_sqlite(chunks: list[dict], query_fn, threshold: float) -> dict:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "eval_kb.db"

        t_write_start = time.perf_counter()
        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                embedding TEXT NOT NULL
            )
            """
        )
        for ch in chunks:
            cur.execute(
                "INSERT INTO chunks (source, chunk_index, text, embedding) VALUES (?, ?, ?, ?)",
                (ch["source"], ch["chunk_index"], ch["text"], json.dumps(ch["embedding"])),
            )
        conn.commit()
        conn.close()
        write_ms = (time.perf_counter() - t_write_start) * 1000.0
        db_bytes = db_path.stat().st_size

        in_corpus_total = 0
        top1_hits = 0
        top3_hits = 0
        out_corpus_total = 0
        out_rejected = 0
        query_latencies_ms = []
        per_query_rows = []

        for item in EVAL_QUERIES:
            q_text = item["query"]
            q_vec = query_fn(q_text)

            t_q_start = time.perf_counter()
            conn = sqlite3.connect(str(db_path))
            cur = conn.cursor()
            cur.execute("SELECT id, source, chunk_index, text, embedding FROM chunks")
            rows = cur.fetchall()
            conn.close()

            q_lower = q_text.lower()
            scored = []
            for row_id, source, chunk_index, text, emb_json in rows:
                emb = json.loads(emb_json)
                score = cosine_similarity(q_vec, emb)
                s_lower = source.lower()
                s_name = s_lower.replace(".txt", "").replace(".md", "")
                if s_name in q_lower or s_lower in q_lower:
                    score += 0.20
                if score >= threshold:
                    scored.append((score, source, chunk_index))
            scored.sort(key=lambda x: x[0], reverse=True)
            top = scored[:TOP_K]
            q_ms = (time.perf_counter() - t_q_start) * 1000.0
            query_latencies_ms.append(q_ms)

            top_sources = [s for _, s, _ in top]
            top1_src = top_sources[0] if top_sources else None
            top1_score = top[0][0] if top else 0.0

            if item["in_corpus"]:
                in_corpus_total += 1
                hit1 = top1_src == item["expected_source"]
                hit3 = item["expected_source"] in top_sources
                if hit1:
                    top1_hits += 1
                if hit3:
                    top3_hits += 1
                status = "PASS" if hit3 else "FAIL"
            else:
                out_corpus_total += 1
                rejected = len(top) == 0
                if rejected:
                    out_rejected += 1
                status = "PASS (rejected)" if rejected else "FAIL (false positive)"

            per_query_rows.append(
                {
                    "query": q_text,
                    "expected": item["expected_source"] or "<none>",
                    "top1": top1_src or "<none>",
                    "score": top1_score,
                    "latency_ms": q_ms,
                    "status": status,
                }
            )

        # Benchmark SQLite load + pure-Python cosine scan at exact 1024-dim embedding size
        dim_db_path = Path(tmpdir) / "eval_1024d.db"
        conn = sqlite3.connect(str(dim_db_path))
        cur = conn.cursor()
        cur.execute(
            "CREATE TABLE chunks (id INTEGER PRIMARY KEY, source TEXT, chunk_index INTEGER, text TEXT, embedding TEXT)"
        )
        dummy_vec = [0.03125] * QWEN3_EMBEDDING_DIM
        dummy_json = json.dumps(dummy_vec)
        for idx, ch in enumerate(chunks):
            cur.execute(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
                (idx + 1, ch["source"], ch["chunk_index"], ch["text"], dummy_json),
            )
        conn.commit()
        conn.close()

        scan_1024_times = []
        for _ in range(10):
            t_s = time.perf_counter()
            conn = sqlite3.connect(str(dim_db_path))
            cur = conn.cursor()
            cur.execute("SELECT id, source, chunk_index, text, embedding FROM chunks")
            for _, _, _, _, emb_json in cur.fetchall():
                cosine_similarity(dummy_vec, json.loads(emb_json))
            conn.close()
            scan_1024_times.append((time.perf_counter() - t_s) * 1000.0)

        return {
            "write_ms": write_ms,
            "db_bytes": db_bytes,
            "in_corpus_total": in_corpus_total,
            "top1_hits": top1_hits,
            "top3_hits": top3_hits,
            "out_corpus_total": out_corpus_total,
            "out_rejected": out_rejected,
            "avg_query_ms": sum(query_latencies_ms) / len(query_latencies_ms),
            "avg_1024d_scan_ms": sum(scan_1024_times) / len(scan_1024_times),
            "per_query": per_query_rows,
        }


def main():
    parser = argparse.ArgumentParser(description="Benchmark Foundry-Local-RAG retrieval pipeline.")
    parser.add_argument("--live", action="store_true", help="Use live Foundry Local SDK embeddings.")
    args = parser.parse_args()

    docs, total_words = load_txt_corpus(DOCS_DIR)
    t_chunk_start = time.perf_counter()
    chunks = []
    for doc in docs:
        for i, text in enumerate(chunk_text_exact(doc["text"])):
            chunks.append({"source": doc["source"], "chunk_index": i, "text": text})
    chunk_ms = (time.perf_counter() - t_chunk_start) * 1000.0

    mode = "offline-tfidf"
    threshold = OFFLINE_SIMILARITY_THRESHOLD
    emb_model = None

    if args.live:
        from foundry_local_sdk import Configuration, FoundryLocalManager

        mode = f"live-{EMBEDDING_MODEL}"
        threshold = SIMILARITY_THRESHOLD
        FoundryLocalManager.initialize(Configuration(app_name="foundry_rag_eval"))
        manager = FoundryLocalManager.instance
        emb_model = manager.catalog.get_model(EMBEDDING_MODEL)
        emb_model.load()
        emb_client = emb_model.get_embedding_client()
        resp = emb_client.generate_embeddings([c["text"] for c in chunks])
        for c, item in zip(chunks, resp.data):
            c["embedding"] = item.embedding
        vec_dim = len(chunks[0]["embedding"]) if chunks else 0

        def query_fn(q: str) -> list[float]:
            return emb_client.generate_embedding(q).data[0].embedding
    else:
        encode, vec_dim = build_tfidf_vectorizer([c["text"] for c in chunks])
        for c in chunks:
            c["embedding"] = encode(c["text"])
        query_fn = encode

    try:
        metrics = write_and_query_sqlite(chunks, query_fn, threshold)
    finally:
        if emb_model is not None:
            emb_model.unload()

    print("=" * 72)
    print("FOUNDRY-LOCAL-RAG RETRIEVAL BENCHMARK")
    print("=" * 72)
    print(f"Mode:                       {mode}")
    print(f"Documents (.txt):           {len(docs)} ({total_words} words)")
    print(f"Chunk config:               CHUNK_SIZE={CHUNK_SIZE}, CHUNK_OVERLAP={CHUNK_OVERLAP}")
    print(f"Total chunks generated:     {len(chunks)}")
    print(f"Vector dimension:           {vec_dim}")
    print(f"Chunking time:              {chunk_ms:.2f} ms")
    print(f"SQLite write + commit:      {metrics['write_ms']:.2f} ms ({metrics['db_bytes'] / 1024:.1f} KB)")
    print(f"Avg SQLite query scan:      {metrics['avg_query_ms']:.2f} ms")
    print(
        f"Avg 1024-dim scan (SQLite): {metrics['avg_1024d_scan_ms']:.2f} ms "
        f"(over N={len(chunks)} chunks, matching {EMBEDDING_MODEL} dimension)"
    )
    print(
        f"In-corpus Top-1 accuracy:   {metrics['top1_hits']}/{metrics['in_corpus_total']} "
        f"({100.0 * metrics['top1_hits'] / metrics['in_corpus_total']:.1f}%)"
    )
    print(
        f"In-corpus Top-3 recall:     {metrics['top3_hits']}/{metrics['in_corpus_total']} "
        f"({100.0 * metrics['top3_hits'] / metrics['in_corpus_total']:.1f}%)"
    )
    print(
        f"Out-of-corpus rejections:   {metrics['out_rejected']}/{metrics['out_corpus_total']} "
        f"(threshold={threshold:.2f})"
    )
    if not args.live:
        print("Live LLM & ONNX inference:  Skipped in offline mode (pass --live when Foundry Local SDK is installed)")
    print("-" * 72)
    for row in metrics["per_query"]:
        print(
            f"[{row['status']}] score={row['score']:.3f} | "
            f"expected={row['expected']} | top1={row['top1']} | "
            f"{row['latency_ms']:.2f} ms | {row['query']}"
        )
    print("=" * 72)


if __name__ == "__main__":
    main()
