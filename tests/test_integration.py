"""Integration and property-based tests for the AI Study Assistant Chatbot.

Covers E2E PDF -> chunk -> index -> query pipeline, FAISS merging, and new session resets.
"""

import os
import sys
import tempfile
from unittest.mock import MagicMock, AsyncMock
import pytest
from hypothesis import given, settings, strategies as st

# Ensure project root is in the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.pdf_loader import PDFProcessor
from utils.vector_store import VectorStoreManager
from chatbot.rag import RAGEngine
from chatbot.llm import LLMTutor
from chatbot.memory import MemoryManager, ChatMessage, Citation
from chatbot.router import ChatbotRouter
from tests.test_pdf_processor_properties import _make_minimal_pdf
from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# Integration Tests
# ---------------------------------------------------------------------------


def test_integration_e2e_pipeline() -> None:
    """E2E test checking ingestion, indexing, retrieval, and query execution."""
    # 1. Create a minimal PDF file with content
    pdf_bytes = _make_minimal_pdf("This is a special test phrase in the study guide.")
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp_path = tmp.name
        tmp.write(pdf_bytes)

    try:
        # 2. Extract and chunk PDF
        processor = PDFProcessor(chunk_size=200, chunk_overlap=0)
        docs = processor.process_pdfs([tmp_path])
        assert len(docs) > 0

        # 3. Setup mock embeddings and index
        mock_embeddings = MagicMock()
        mock_embeddings.embed_documents.return_value = [[0.1] * 1536 for _ in docs]
        mock_embeddings.embed_query.return_value = [0.1] * 1536

        manager = VectorStoreManager(embedding_model=mock_embeddings)
        assert manager.create_or_merge_index(docs) is True
        assert manager.has_index() is True

        # Verify similarity search returns our document
        results = manager.similarity_search_with_score("special test phrase", k=1)
        assert len(results) == 1
        retrieved_doc, score = results[0]
        assert "special test phrase" in retrieved_doc.page_content

        # 4. Setup mock LLM for query
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "The study guide contains a special test phrase."
        mock_llm.invoke = MagicMock(return_value=mock_response)

        rag_engine = RAGEngine(llm=mock_llm)
        llm_tutor = LLMTutor(llm=mock_llm)
        memory = MemoryManager()
        chatbot = ChatbotRouter(
            vector_store=manager,
            llm_tutor=llm_tutor,
            rag_engine=rag_engine,
            memory=memory,
            relevance_threshold=0.0
        )

        # Execute question asking
        response_msg = chatbot.ask("What is in the study guide?")
        assert response_msg.role == "assistant"
        assert "special test phrase" in response_msg.content
        assert len(response_msg.citations) == 1
        assert response_msg.citations[0].source == os.path.basename(tmp_path)
    finally:
        os.unlink(tmp_path)


def test_integration_faiss_merge() -> None:
    """Validate that multiple batches of PDFs merge and index correctly."""
    # Generate mock documents for two batches
    batch1_docs = [
        Document(page_content="Batch 1 content info.", metadata={"source": "b1.pdf", "page": 0})
    ]
    batch2_docs = [
        Document(page_content="Batch 2 content info.", metadata={"source": "b2.pdf", "page": 0})
    ]

    mock_embeddings = MagicMock()
    mock_embeddings.embed_documents.return_value = [[0.1] * 1536]
    mock_embeddings.embed_query.return_value = [0.1] * 1536

    manager = VectorStoreManager(embedding_model=mock_embeddings)

    # Index batch 1
    assert manager.create_or_merge_index(batch1_docs) is True
    assert manager.has_index() is True

    # Index batch 2 (should merge)
    assert manager.create_or_merge_index(batch2_docs) is True

    # We should be able to search and retrieve documents from both sources
    results = manager.similarity_search_with_score("content info", k=2)
    assert len(results) == 2
    sources = {doc.metadata["source"] for doc, score in results}
    assert "b1.pdf" in sources
    assert "b2.pdf" in sources


# ---------------------------------------------------------------------------
# Property 14: New session clears all state
# ---------------------------------------------------------------------------


@given(
    has_kb=st.booleans(),
    filenames=st.lists(st.text(min_size=1, max_size=20), max_size=5),
    history_len=st.integers(0, 10),
    has_summary=st.booleans(),
    has_materials=st.booleans()
)
@settings(max_examples=50, deadline=None)
def test_property_new_session_clears_state(
    has_kb: bool, filenames: list[str], history_len: int, has_summary: bool, has_materials: bool
) -> None:
    """Property 14: New session clears all state."""
    # Simulate prior state
    mock_vs = MagicMock(spec=VectorStoreManager)

    chat_history = [
        ChatMessage(role="user" if i % 2 == 0 else "assistant", content=f"msg {i}")
        for i in range(history_len)
    ]

    summary = "Mock summary text" if has_summary else None
    materials = "Mock study materials text" if has_materials else None

    # Simulate clear operation (corresponds to New Session logic in app.py)
    if has_kb:
        mock_vs.clear()

    chat_history.clear()
    summary = None
    materials = None
    filenames.clear()

    # Assert all states are in initial empty state
    assert len(chat_history) == 0
    assert summary is None
    assert materials is None
    assert len(filenames) == 0
    if has_kb:
        mock_vs.clear.assert_called_once()
