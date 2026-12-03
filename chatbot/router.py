"""Chatbot router and coordinator.

Defines ChatbotRouter.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
from typing import Any

from chatbot.memory import ChatMessage, MemoryManager, Citation
from chatbot.llm import LLMTutor
from chatbot.rag import RAGEngine
from utils.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)


class ChatbotRouter:
    """Coordinates conversation history, RAG, and LLM routes."""

    def __init__(
        self,
        vector_store: VectorStoreManager,
        llm_tutor: LLMTutor,
        rag_engine: RAGEngine,
        memory: MemoryManager,
        retrieval_k: int = 5,
        relevance_threshold: float = 0.7,
    ) -> None:
        """Initialise ChatbotRouter.

        Args:
            vector_store: VectorStoreManager.
            llm_tutor: LLMTutor engine.
            rag_engine: RAGEngine.
            memory: MemoryManager for chat history.
            retrieval_k: Number of retrieved passages.
            relevance_threshold: Score relevance filter threshold.
        """
        if not (1 <= retrieval_k <= 20):
            raise ValueError(f"retrieval_k must be in [1, 20], got {retrieval_k}")
        if not (0.0 <= relevance_threshold <= 1.0):
            raise ValueError(f"relevance_threshold must be in [0.0, 1.0], got {relevance_threshold}")

        self.vector_store = vector_store
        self.llm_tutor = llm_tutor
        self.rag_engine = rag_engine
        self.memory = memory
        self.retrieval_k = retrieval_k
        self.relevance_threshold = relevance_threshold

    def get_history(self) -> list[ChatMessage]:
        """Return a copy of the message history."""
        return self.memory.get_history()

    def clear_history(self) -> None:
        """Clear chat memory."""
        self.memory.clear_history()

    def export_history_txt(self) -> str:
        """Export history to text."""
        return self.memory.export_history_txt()

    def ask(self, question: str) -> ChatMessage:
        """Submit user query and route to either RAG or LLM tutor response."""
        user_message = ChatMessage(role="user", content=question)
        self.memory.add_message(user_message)

        # History prior to this message
        prior_history = self.memory.get_history()[:-1]

        answer_text = ""
        citations: list[Citation] = []

        if self.vector_store.has_index():
            results = self.vector_store.similarity_search_with_score(question, k=self.retrieval_k)
            filtered_docs = [doc for doc, score in results if score >= self.relevance_threshold]

            if filtered_docs:
                logger.info("ChatbotRouter: Context found. Routing to RAG.")
                rag_res = self.rag_engine.query_with_context(question, filtered_docs, prior_history)
                answer_text = rag_res.answer
                citations = rag_res.citations if rag_res.success else []
            else:
                logger.info("ChatbotRouter: Context not found above threshold. Routing to LLM tutor.")
                answer_text = self.llm_tutor.query(question, prior_history)
        else:
            logger.info("ChatbotRouter: No PDF loaded. Routing to LLM tutor.")
            answer_text = self.llm_tutor.query(question, prior_history)

        assistant_message = ChatMessage(
            role="assistant",
            content=answer_text,
            citations=citations
        )
        self.memory.add_message(assistant_message)
        return assistant_message
