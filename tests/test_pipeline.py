"""
Unit tests for core offline RAG primitives (chunking, cosine similarity,
dual-prompt routing, and streaming safety guardrails).
"""

import math
import sys
import types
from pathlib import Path

# Ensure repo root is importable when running `pytest` from any cwd
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Stub optional Microsoft Foundry Local SDK so core pipeline logic is testable offline
if "foundry_local_sdk" not in sys.modules:
    sdk_mod = types.ModuleType("foundry_local_sdk")
    sdk_mod.Configuration = object
    sdk_mod.FoundryLocalManager = object
    openai_mod = types.ModuleType("foundry_local_sdk.openai")
    chat_client_mod = types.ModuleType("foundry_local_sdk.openai.chat_client")
    chat_client_mod.ChatClientSettings = object
    sys.modules["foundry_local_sdk"] = sdk_mod
    sys.modules["foundry_local_sdk.openai"] = openai_mod
    sys.modules["foundry_local_sdk.openai.chat_client"] = chat_client_mod

from config import SYSTEM_PROMPT_CHAT, SYSTEM_PROMPT_RAG  # noqa: E402
from ingest import chunk_text  # noqa: E402
from rag_pipeline import RAGPipeline, cosine_similarity  # noqa: E402


def _make_chunk(content: str):
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(delta=types.SimpleNamespace(content=content))]
    )


def test_chunk_text_respects_sentence_boundaries_and_overlap():
    text = (
        "Sentence one has five words. "
        "Sentence two has five words. "
        "Sentence three has five words. "
        "Sentence four has five words."
    )
    chunks = chunk_text(text, chunk_size=10, overlap=3)
    assert len(chunks) >= 2
    first_tail = chunks[0].split()[-3:]
    second_head = chunks[1].split()[:3]
    assert first_tail == second_head


def test_chunk_text_handles_empty_input():
    assert chunk_text("   ") == []


def test_cosine_similarity_identities_and_zero_vector():
    assert math.isclose(cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 1.0, rel_tol=1e-6)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, abs_tol=1e-9)
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0


def test_dual_prompt_routing_switches_between_rag_and_chat():
    pipeline = RAGPipeline()
    ctx = "Source: rag_overview.txt\nRAG combines retrieval."
    rag_msgs = pipeline._build_messages("What is RAG?", context=ctx)
    assert rag_msgs[0]["role"] == "system"
    assert rag_msgs[0]["content"] == SYSTEM_PROMPT_RAG.format(context=ctx)
    assert "Source: rag_overview.txt" in rag_msgs[0]["content"]
    assert rag_msgs[-1]["content"] == "What is RAG?"

    chat_msgs = pipeline._build_messages("Hello there", context="")
    assert chat_msgs[0]["role"] == "system"
    assert chat_msgs[0]["content"] == SYSTEM_PROMPT_CHAT
    assert chat_msgs[-1]["content"] == "Hello there"


def test_safe_stream_strips_reasoning_think_block():
    pipeline = RAGPipeline()
    raw = [
        _make_chunk("<think>internal "),
        _make_chunk("chain of thought</think>Final "),
        _make_chunk("grounded answer."),
    ]
    output = "".join(pipeline._safe_stream(raw, is_chat_mode=False))
    assert "<think>" not in output
    assert "internal" not in output
    assert "Final" in output and "grounded answer." in output


def test_safe_stream_halts_on_prompt_bleed():
    pipeline = RAGPipeline()
    raw = [
        _make_chunk("RAG retrieves context. "),
        _make_chunk("Rule: use only facts stated in the prompt."),
        _make_chunk(" This tail must never be emitted."),
    ]
    output = "".join(pipeline._safe_stream(raw, is_chat_mode=False))
    assert "RAG retrieves context." in output
    assert "never be emitted" not in output
