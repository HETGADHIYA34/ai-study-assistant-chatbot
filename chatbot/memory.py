"""Conversation history and memory management module.

Defines Citation, ChatMessage, and MemoryManager.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class Citation:
    """Represents a reference to a source PDF and page number."""
    source: str
    page: Optional[int] = None


@dataclass
class ChatMessage:
    """Represents a single message in the chat history."""
    role: str  # "user" | "assistant"
    content: str
    citations: list[Citation] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)


class MemoryManager:
    """Manages chat session history and history exports."""

    def __init__(self) -> None:
        """Initialise MemoryManager with empty history."""
        self._history: list[ChatMessage] = []

    def get_history(self) -> list[ChatMessage]:
        """Return a copy of the chat history."""
        return self._history.copy()

    def add_message(self, message: ChatMessage) -> None:
        """Append a ChatMessage to history."""
        self._history.append(message)

    def clear_history(self) -> None:
        """Clear all messages from the history."""
        self._history.clear()
        logger.info("MemoryManager: Chat history cleared.")

    def export_history_txt(self) -> str:
        """Export the chat history as a plain-text string."""
        if not self._history:
            return ""

        blocks = []
        for msg in self._history:
            time_str = msg.timestamp.strftime("%H:%M:%S")
            blocks.append(f"[{msg.role.upper()}] {time_str}\n{msg.content}\n---\n")
        return "".join(blocks)
