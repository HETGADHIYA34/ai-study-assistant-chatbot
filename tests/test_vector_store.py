"""Unit tests for utils/vector_store.py.

Tests cover VectorStoreManager.__init__, has_index, clear, and embedding retry behavior.
"""

import os
import sys
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.vector_store import VectorStoreManager


def _make_manager() -> VectorStoreManager:
    """Return a VectorStoreManager backed by a mock embedding model."""
    mock_embeddings = MagicMock()
    return VectorStoreManager(embedding_model=mock_embeddings)


# ---------------------------------------------------------------------------
# __init__
# ---------------------------------------------------------------------------


def test_init_stores_embedding_model() -> None:
    """Constructor should store the supplied embedding model."""
    mock_embeddings = MagicMock()
    manager = VectorStoreManager(embedding_model=mock_embeddings)
    assert manager._embedding_model is mock_embeddings


def test_init_index_is_none() -> None:
    """Constructor should initialise _index to None."""
    manager = _make_manager()
    assert manager._index is None


# ---------------------------------------------------------------------------
# has_index
# ---------------------------------------------------------------------------


def test_has_index_returns_false_when_no_index() -> None:
    """has_index() must return False immediately after construction."""
    manager = _make_manager()
    assert manager.has_index() is False


def test_has_index_returns_true_when_index_set() -> None:
    """has_index() must return True when _index is set to a non-None value."""
    manager = _make_manager()
    manager._index = MagicMock()  # simulate an index being present
    assert manager.has_index() is True


def test_has_index_returns_false_after_clear() -> None:
    """has_index() must return False after clear() is called."""
    manager = _make_manager()
    manager._index = MagicMock()  # put something in
    manager.clear()
    assert manager.has_index() is False


# ---------------------------------------------------------------------------
# clear
# ---------------------------------------------------------------------------


def test_clear_sets_index_to_none() -> None:
    """clear() must set _index to None."""
    manager = _make_manager()
    manager._index = MagicMock()
    manager.clear()
    assert manager._index is None


def test_clear_on_empty_manager_is_idempotent() -> None:
    """clear() on an already-empty manager should not raise."""
    manager = _make_manager()
    manager.clear()  # _index is already None — must not raise
    assert manager._index is None


def test_clear_logs_info(caplog: pytest.LogCaptureFixture) -> None:
    """clear() should emit at least one INFO-level log message."""
    import logging

    manager = _make_manager()
    with caplog.at_level(logging.INFO, logger="utils.vector_store"):
        manager.clear()

    assert any(
        record.levelno == logging.INFO for record in caplog.records
    ), "Expected an INFO log message from clear(), but none was found."


# ---------------------------------------------------------------------------
# _embed_with_retry
# ---------------------------------------------------------------------------


def test_embed_with_retry_success_on_first_attempt() -> None:
    """_embed_with_retry returns embeddings when the first call succeeds."""
    mock_embeddings = MagicMock()
    mock_embeddings.embed_documents.return_value = [[0.1, 0.2], [0.3, 0.4]]
    manager = VectorStoreManager(embedding_model=mock_embeddings)

    result = manager._embed_with_retry(["hello", "world"])

    assert result == [[0.1, 0.2], [0.3, 0.4]]
    mock_embeddings.embed_documents.assert_called_once_with(["hello", "world"])


def test_embed_with_retry_retries_on_api_error_then_succeeds() -> None:
    """_embed_with_retry retries and returns on a later successful attempt."""
    from google.api_core.exceptions import GoogleAPIError

    mock_embeddings = MagicMock()
    mock_embeddings.embed_documents.side_effect = [
        GoogleAPIError("transient"),
        [[0.5, 0.6]],
    ]
    manager = VectorStoreManager(embedding_model=mock_embeddings)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("time.sleep", lambda _: None)  # skip actual delays
        result = manager._embed_with_retry(["test"])

    assert result == [[0.5, 0.6]]
    assert mock_embeddings.embed_documents.call_count == 2


def test_embed_with_retry_raises_after_all_attempts_exhausted() -> None:
    """_embed_with_retry raises GoogleAPIError after 4 total failed attempts."""
    from google.api_core.exceptions import GoogleAPIError

    mock_embeddings = MagicMock()
    mock_embeddings.embed_documents.side_effect = GoogleAPIError("persistent")
    manager = VectorStoreManager(embedding_model=mock_embeddings)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("time.sleep", lambda _: None)
        with pytest.raises(GoogleAPIError):
            manager._embed_with_retry(["fail"])

    assert mock_embeddings.embed_documents.call_count == 4


def test_embed_with_retry_logs_warning_on_each_retry(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """_embed_with_retry logs a WARNING for each retry attempt."""
    import logging

    from google.api_core.exceptions import GoogleAPIError

    mock_embeddings = MagicMock()
    mock_embeddings.embed_documents.side_effect = GoogleAPIError("err")
    manager = VectorStoreManager(embedding_model=mock_embeddings)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("time.sleep", lambda _: None)
        with caplog.at_level(logging.WARNING, logger="utils.vector_store"):
            with pytest.raises(GoogleAPIError):
                manager._embed_with_retry(["x"])

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    # 3 retries → 3 WARNING messages
    assert len(warnings) == 3


# ---------------------------------------------------------------------------
# Stub methods still raise NotImplementedError
# ---------------------------------------------------------------------------


def test_create_or_merge_index_is_stub() -> None:
    """create_or_merge_index returns False (not raises) when documents list has no content."""
    manager = _make_manager()
    result = manager.create_or_merge_index([])
    assert result is False


def test_similarity_search_is_stub() -> None:
    """similarity_search_with_score returns empty list when no index exists."""
    manager = _make_manager()
    result = manager.similarity_search_with_score("query")
    assert result == []


# ---------------------------------------------------------------------------
# Property 13: Embedding retry then fail-safe
# Feature: ai-study-assistant, Property 13: Embedding retry then fail-safe
# ---------------------------------------------------------------------------


from hypothesis import given, settings, strategies as st  # noqa: E402
from google.api_core.exceptions import GoogleAPIError  # noqa: E402


@given(chunk_count=st.integers(min_value=1, max_value=10))
@settings(max_examples=50)
def test_property_embedding_retry_then_failsafe(chunk_count: int) -> None:
    """Property 13: Embedding retry then fail-safe.

    Validates: Requirements 3.5, 3.6
    """
    mock_embeddings = MagicMock()
    mock_embeddings.embed_documents.side_effect = GoogleAPIError("transient")
    manager = VectorStoreManager(embedding_model=mock_embeddings)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("time.sleep", lambda _: None)
        with pytest.raises(GoogleAPIError):
            manager._embed_with_retry(["chunk"] * chunk_count)

    assert mock_embeddings.embed_documents.call_count == 4
    assert manager.has_index() is False
