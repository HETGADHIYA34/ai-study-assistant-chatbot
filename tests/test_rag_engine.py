"""Unit and property-based tests for chatbot/rag.py and chatbot/router.py.

Tests parameter validation, prompt building, citation extraction, and routing behaviors.
"""

import os
import sys
import pytest
from unittest.mock import MagicMock
from hypothesis import given, settings, strategies as st

# Ensure project root is in the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from chatbot.rag import RAGEngine, RAGResponse
from chatbot.memory import ChatMessage, Citation, MemoryManager
from chatbot.llm import LLMTutor
from chatbot.router import ChatbotRouter
from utils.vector_store import VectorStoreManager
from chatbot.prompts import RAG_SYSTEM_PROMPT
from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# Unit Tests: Initialisation and Validation
# ---------------------------------------------------------------------------


def test_rag_engine_init_validation() -> None:
    """Validate constructor parameter constraints."""
    mock_llm = MagicMock()

    # Valid values should not raise
    RAGEngine(mock_llm, history_window=1)
    RAGEngine(mock_llm, history_window=10)

    # Invalid history_window
    with pytest.raises(ValueError):
        RAGEngine(mock_llm, history_window=0)
    with pytest.raises(ValueError):
        RAGEngine(mock_llm, history_window=11)


# ---------------------------------------------------------------------------
# Unit Tests: Citation Extraction & Prompt Building
# ---------------------------------------------------------------------------


def test_extract_citations() -> None:
    """Validate citation extraction and deduplication."""
    mock_llm = MagicMock()
    engine = RAGEngine(mock_llm)

    docs = [
        Document(page_content="c1", metadata={"source": "a.pdf", "page": 1}),
        Document(page_content="c2", metadata={"source": "a.pdf", "page": 1}),  # duplicate
        Document(page_content="c3", metadata={"source": "b.pdf", "page": 2}),
        Document(page_content="c4", metadata={"source": "c.pdf"}),  # missing page
    ]

    citations = engine._extract_citations(docs)
    assert len(citations) == 3
    assert citations[0] == Citation(source="a.pdf", page=1)
    assert citations[1] == Citation(source="b.pdf", page=2)
    assert citations[2] == Citation(source="c.pdf", page=None)


def test_build_prompt() -> None:
    """Validate prompt building with context chunks and chat history."""
    mock_llm = MagicMock()
    engine = RAGEngine(mock_llm)

    context_docs = [
        Document(page_content="Content of chunk 1", metadata={"source": "doc.pdf", "page": 0}),
        Document(page_content="Content of chunk 2", metadata={"source": "doc.pdf", "page": 1}),
    ]
    history = [
        ChatMessage(role="user", content="Hi"),
        ChatMessage(role="assistant", content="Hello"),
    ]

    prompt = engine._build_prompt("How are you?", context_docs, history)
    assert "Passage 1:\nContent of chunk 1" in prompt
    assert "Passage 2:\nContent of chunk 2" in prompt
    assert "User: Hi" in prompt
    assert "Assistant: Hello" in prompt
    assert "Question: How are you?" in prompt


# ---------------------------------------------------------------------------
# Property-Based Tests: Router Decisions
# ---------------------------------------------------------------------------


@given(question=st.text(min_size=1, max_size=100))
@settings(max_examples=50, deadline=None)
def test_property_no_knowledge_base_routes_to_llm(question: str) -> None:
    """Property: Routing to LLM tutor when no PDF is indexed."""
    mock_vs = MagicMock(spec=VectorStoreManager)
    mock_vs.has_index.return_value = False

    mock_llm = MagicMock(spec=LLMTutor)
    def mock_llm_query(q, h):
        return "Casual Tutor Answer"
    mock_llm.query = mock_llm_query

    mock_rag = MagicMock(spec=RAGEngine)
    memory = MemoryManager()

    router = ChatbotRouter(
        vector_store=mock_vs,
        llm_tutor=mock_llm,
        rag_engine=mock_rag,
        memory=memory
    )

    response = router.ask(question)
    assert response.content == "Casual Tutor Answer"
    assert response.citations == []
    mock_vs.similarity_search_with_score.assert_not_called()


@given(score=st.floats(min_value=0.0, max_value=0.699))
@settings(max_examples=50, deadline=None)
def test_property_low_relevance_routes_to_llm(score: float) -> None:
    """Property: Routing to LLM tutor when similarity scores are below threshold."""
    mock_vs = MagicMock(spec=VectorStoreManager)
    mock_vs.has_index.return_value = True
    mock_vs.similarity_search_with_score.return_value = [
        (Document(page_content="Some page text", metadata={"source": "x.pdf"}), score)
    ]

    mock_llm = MagicMock(spec=LLMTutor)
    def mock_llm_query(q, h):
        return "Casual Tutor Answer (Low Relevance)"
    mock_llm.query = mock_llm_query

    mock_rag = MagicMock(spec=RAGEngine)
    memory = MemoryManager()

    router = ChatbotRouter(
        vector_store=mock_vs,
        llm_tutor=mock_llm,
        rag_engine=mock_rag,
        memory=memory,
        relevance_threshold=0.7
    )

    response = router.ask("Specific query")
    assert response.content == "Casual Tutor Answer (Low Relevance)"
    assert response.citations == []
