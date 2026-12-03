"""FAISS vector store management for the AI Study Assistant Chatbot.

Wraps a LangChain FAISS index, providing creation, merging, similarity
search, and lifecycle management (clear, has_index) backed by
GoogleGenerativeAIEmbeddings.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from google.api_core.exceptions import GoogleAPIError
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Manages a FAISS in-memory vector index for document retrieval.

    Wraps a :class:`~langchain_community.vectorstores.FAISS` index and
    exposes high-level operations used by the RAG pipeline: index creation
    and merging, similarity search with relevance scores, and session
    lifecycle controls (clear, has_index).
    """

    def __init__(self, embedding_model: GoogleGenerativeAIEmbeddings) -> None:
        """Initialise the manager with an embedding model and no index."""
        self._embedding_model: GoogleGenerativeAIEmbeddings = embedding_model
        self._index: Optional[FAISS] = None

    def has_index(self) -> bool:
        """Return whether an active FAISS index exists."""
        return self._index is not None

    def clear(self) -> None:
        """Discard the current FAISS index and reset to the empty state."""
        self._index = None
        logger.info("VectorStoreManager: index cleared.")

    def _embed_with_retry(self, texts: list[str]) -> list[list[float]]:
        """Embed *texts* with exponential back-off on transient API errors."""
        delays = [1, 2, 4]
        last_exception: Optional[GoogleAPIError] = None

        for attempt in range(4):
            try:
                return self._embedding_model.embed_documents(texts)
            except GoogleAPIError as exc:
                last_exception = exc
                if attempt < len(delays):
                    wait = delays[attempt]
                    logger.warning(
                        "Embedding API error on attempt %d/%d — retrying in %d s: %s",
                        attempt + 1,
                        4,
                        wait,
                        exc,
                    )
                    time.sleep(wait)

        raise last_exception  # type: ignore[misc]

    def create_or_merge_index(self, documents: list[Document]) -> bool:
        """Create a new FAISS index or merge *documents* into the existing one."""
        if not documents:
            return False
        try:
            if not self.has_index():
                logger.info("VectorStoreManager: creating new FAISS index with %d document(s).", len(documents))
                self._index = FAISS.from_documents(documents, self._embedding_model)
            else:
                logger.info("VectorStoreManager: merging %d document(s) into existing index.", len(documents))
                temp_index = FAISS.from_documents(documents, self._embedding_model)
                self._index.merge_from(temp_index)
            logger.info("VectorStoreManager: index operation completed successfully.")
            return True
        except Exception as exc:
            logger.error("VectorStoreManager: failed to create or merge index — %s", exc)
            raise exc

    def similarity_search_with_score(
        self, query: str, k: int = 5
    ) -> list[tuple[Document, float]]:
        """Retrieve the top-*k* most relevant documents for *query*."""
        if not self.has_index():
            logger.warning("VectorStoreManager: similarity_search_with_score called with no index; returning [].")
            return []
        return self._index.similarity_search_with_score(query, k=k)
