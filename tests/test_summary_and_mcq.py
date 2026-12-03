"""Unit and property-based tests for chatbot/summary_generator.py and chatbot/mcq_generator.py.

Tests summary generation, heading detection, and MCQ count clamping invariants.
"""

import os
import sys
from unittest.mock import MagicMock
import pytest
from hypothesis import given, settings, strategies as st

# Ensure project root is in the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from chatbot.summary_generator import SummaryGenerator, SummaryResult
from chatbot.mcq_generator import MCQGenerator
from utils.vector_store import VectorStoreManager
from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# SummaryGenerator Tests
# ---------------------------------------------------------------------------


def test_summary_generator_no_index() -> None:
    """generate() should raise ValueError if no index exists."""
    mock_vs = MagicMock(spec=VectorStoreManager)
    mock_vs.has_index.return_value = False
    mock_llm = MagicMock()

    generator = SummaryGenerator(mock_vs, mock_llm)
    with pytest.raises(ValueError) as excinfo:
        generator.generate()
    assert "Please upload a PDF document to generate a summary." in str(excinfo.value)


def test_summary_generator_missing_headings() -> None:
    """chapter_summary should be None if no headings are detected."""
    mock_vs = MagicMock(spec=VectorStoreManager)
    mock_vs.has_index.return_value = True
    mock_vs.similarity_search_with_score.return_value = [
        (Document(page_content="Text chunk", metadata={"source": "doc.pdf"}), 0.9)
    ]

    mock_llm = MagicMock()
    # Mock LLM responses:
    # 1. Overview response
    # 2. Chapter response (indicating no headings detected)
    # 3. Key points response
    mock_overview = MagicMock()
    mock_overview.content = "Overview summary text"

    mock_chapter = MagicMock()
    mock_chapter.content = "Section-level summary is unavailable for this document"

    mock_keypoints = MagicMock()
    mock_keypoints.content = "• Point 1\n• Point 2\n• Point 3\n• Point 4\n• Point 5"

    mock_llm.invoke.side_effect = [mock_overview, mock_chapter, mock_keypoints]

    generator = SummaryGenerator(mock_vs, mock_llm)
    result = generator.generate()

    assert result.overview == "Overview summary text"
    assert result.chapter_summary is None
    assert result.has_chapter_summary is False
    assert len(result.key_points) == 5
    assert result.key_points[0] == "• Point 1"


def test_summary_to_txt() -> None:
    """Validate summary plain text output formatting."""
    mock_vs = MagicMock(spec=VectorStoreManager)
    mock_llm = MagicMock()
    generator = SummaryGenerator(mock_vs, mock_llm)

    result = SummaryResult(
        overview="Overview text",
        chapter_summary="Chapter text",
        key_points=["• Point 1", "• Point 2"],
        has_chapter_summary=True
    )

    expected = (
        "Document Summary\n"
        "================\n"
        "Overview text\n\n"
        "Chapter Summary\n"
        "===============\n"
        "Chapter text\n\n"
        "Key Points\n"
        "==========\n"
        "• Point 1\n"
        "• Point 2"
    )
    assert generator.to_txt(result) == expected


# ---------------------------------------------------------------------------
# MCQGenerator Tests
# ---------------------------------------------------------------------------


def test_mcq_generator_no_index() -> None:
    """MCQ methods should raise ValueError if no index exists."""
    mock_vs = MagicMock(spec=VectorStoreManager)
    mock_vs.has_index.return_value = False
    mock_llm = MagicMock()

    generator = MCQGenerator(mock_vs, mock_llm)
    with pytest.raises(ValueError) as excinfo:
        generator.generate_mcqs()
    assert "Please upload a PDF document to generate study materials." in str(excinfo.value)


@given(count=st.integers(min_value=-1000, max_value=1000))
@settings(max_examples=100)
def test_property_mcq_count_clamping(count: int) -> None:
    """Property 9: MCQ count clamping."""
    mock_vs = MagicMock(spec=VectorStoreManager)
    mock_vs.has_index.return_value = True
    mock_vs.similarity_search_with_score.return_value = [
        (Document(page_content="Context text", metadata={"source": "a.pdf"}), 0.8)
    ]

    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "Response"
    mock_llm.invoke.return_value = mock_response

    generator = MCQGenerator(mock_vs, mock_llm)

    clamped = generator._clamp_count(count)
    expected = max(1, min(count, 50))
    assert clamped == expected

    generator.generate_mcqs(count)

    args, kwargs = mock_llm.invoke.call_args
    prompt_str = args[0]
    assert f"generate exactly {expected} multiple-choice questions" in prompt_str
