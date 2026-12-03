"""Unit and property-based tests for chatbot/memory.py and chatbot/router.py.

Tests history append invariants, routing behavior, export format, and clearing.
"""

import os
import sys
from datetime import datetime
from unittest.mock import MagicMock

import pytest
from hypothesis import given, settings, strategies as st

# Ensure project root is in the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from chatbot.memory import MemoryManager, ChatMessage, Citation
from chatbot.router import ChatbotRouter
from chatbot.llm import LLMTutor
from chatbot.rag import RAGEngine, RAGResponse
from utils.vector_store import VectorStoreManager

# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------


def test_memory_manager_initialisation() -> None:
    """Validate MemoryManager starts empty."""
    memory = MemoryManager()
    assert memory.get_history() == []


def test_clear_history() -> None:
    """Validate clearing history resets internal state."""
    memory = MemoryManager()
    memory.add_message(ChatMessage(role="user", content="Hi"))
    memory.add_message(ChatMessage(role="assistant", content="Hello"))
    memory.clear_history()
    assert memory.get_history() == []


def test_export_history_txt_empty() -> None:
    """Export of empty history should return an empty string."""
    memory = MemoryManager()
    assert memory.export_history_txt() == ""


def test_export_history_txt_content() -> None:
    """Validate export serialisation format."""
    memory = MemoryManager()

    time1 = datetime(2026, 6, 15, 12, 0, 0)
    time2 = datetime(2026, 6, 15, 12, 0, 5)

    memory.add_message(ChatMessage(role="user", content="Question", timestamp=time1))
    memory.add_message(ChatMessage(role="assistant", content="Answer", timestamp=time2))

    expected = (
        "[USER] 12:00:00\nQuestion\n---\n"
        "[ASSISTANT] 12:00:05\nAnswer\n---\n"
    )
    assert memory.export_history_txt() == expected


# ---------------------------------------------------------------------------
# Property-Based Tests
# ---------------------------------------------------------------------------


# Strategy for generating list of mock messages for prior history
_message_strategy = st.builds(
    ChatMessage,
    role=st.sampled_from(["user", "assistant"]),
    content=st.text(min_size=1, max_size=50),
    citations=st.lists(
        st.builds(Citation, source=st.text(min_size=1, max_size=20), page=st.integers(0, 100)),
        max_size=2
    ),
    timestamp=st.just(datetime.utcnow())
)


@given(
    prior_history=st.lists(_message_strategy, max_size=10),
    question=st.text(min_size=1, max_size=100)
)
@settings(max_examples=50, deadline=None)
def test_property_chat_history_append_invariant(
    prior_history: list[ChatMessage], question: str
) -> None:
    """Property: Chat history append invariant under ChatbotRouter."""
    mock_vs = MagicMock(spec=VectorStoreManager)
    mock_vs.has_index.return_value = False

    mock_llm = MagicMock(spec=LLMTutor)
    async def mock_llm_query(q, h):
        return "Mock tutor answer"
    mock_llm.query = mock_llm_query

    mock_rag = MagicMock(spec=RAGEngine)
    memory = MemoryManager()
    for msg in prior_history:
        memory.add_message(msg)

    router = ChatbotRouter(
        vector_store=mock_vs,
        llm_tutor=mock_llm,
        rag_engine=mock_rag,
        memory=memory
    )

    initial_len = len(prior_history)
    router.ask(question)

    new_history = router.get_history()

    # 1. Total messages increase by exactly 2 (user + assistant)
    assert len(new_history) == initial_len + 2

    # 2. Last two roles are user and assistant in that order
    assert new_history[-2].role == "user"
    assert new_history[-2].content == question
    assert new_history[-1].role == "assistant"
    assert new_history[-1].content == "Mock tutor answer"
