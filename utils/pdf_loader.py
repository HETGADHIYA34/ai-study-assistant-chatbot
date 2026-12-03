"""PDF text extraction and chunking module.

This module provides the PDFProcessor class, which handles reading PDF files,
extracting and cleaning their text content, splitting the text into overlapping
chunks, and attaching source metadata to every chunk.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class PDFProcessor:
    """Extracts text from PDF files and splits it into overlapping chunks."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._validate_chunking_params()

    def _validate_chunking_params(self) -> None:
        """Validate chunking configuration before any I/O is attempted."""
        if not (100 <= self.chunk_size <= 2000):
            raise ValueError(
                f"chunk_size must be in [100, 2000], got {self.chunk_size}"
            )
        if not (0 <= self.chunk_overlap <= 500):
            raise ValueError(
                f"chunk_overlap must be in [0, 500], got {self.chunk_overlap}"
            )
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be strictly less "
                f"than chunk_size ({self.chunk_size})"
            )

    def _clean_text(self, text: str) -> str:
        """Strip whitespace and collapse consecutive blank lines."""
        import re
        text = text.strip()
        text = re.sub(r"\n{2,}", "\n\n", text)
        return text

    def extract_text_from_pdf(self, file_path: str) -> list[dict[str, Any]]:
        """Extract text from every page of a PDF file."""
        import os
        try:
            from pypdf import PdfReader
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                f"Could not import pypdf while reading '{file_path}': {exc}"
            ) from exc

        filename = os.path.basename(file_path)
        try:
            reader = PdfReader(file_path)
        except Exception as exc:
            raise RuntimeError(
                f"Could not read '{filename}'. The file may be corrupted."
            ) from exc

        pages: list[dict[str, Any]] = []
        for page_num, page in enumerate(reader.pages):
            try:
                raw = page.extract_text() or ""
            except Exception:
                logger.warning(
                    "Failed to extract text from page %d of '%s'; skipping.",
                    page_num,
                    filename,
                )
                continue

            cleaned = self._clean_text(raw)
            if not cleaned:
                logger.warning(
                    "Page %d of '%s' contains no extractable text; skipping.",
                    page_num,
                    filename,
                )
                continue

            pages.append({"text": cleaned, "page": page_num, "source": filename})

        if not pages:
            raise RuntimeError(
                f"'{filename}' contains no readable text."
            )

        return pages

    def process_pdfs(self, file_paths: list[str]) -> list[Any]:
        """Process one or more PDF files into LangChain Document chunks."""
        from langchain.schema import Document
        from langchain.text_splitter import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        documents: list[Document] = []
        for file_path in file_paths:
            pages = self.extract_text_from_pdf(file_path)
            for page_info in pages:
                chunks = splitter.split_text(page_info["text"])
                for chunk in chunks:
                    documents.append(
                        Document(
                            page_content=chunk,
                            metadata={
                                "source": page_info["source"],
                                "page": page_info["page"],
                            },
                        )
                    )

        return documents
