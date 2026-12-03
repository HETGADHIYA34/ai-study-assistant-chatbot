"""Cross-cutting utilities for the AI Study Assistant Chatbot.

Provides logging setup, UTC timestamp formatting, download filename
generation, and file/path validation used across the application.
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime


def setup_logging(app_version: str) -> logging.Logger:
    """Configure the root logger and log the application startup message."""
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # Avoid adding duplicate handlers if setup_logging is called more than once
    if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.INFO)
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    py_version = sys.version_info
    python_version_str = f"{py_version.major}.{py_version.minor}.{py_version.micro}"
    logger.info(
        "AI Study Assistant Chatbot starting — app_version=%s, python=%s",
        app_version,
        python_version_str,
    )

    return logger


def format_timestamp_utc() -> str:
    """Return the current UTC time as a ``YYYYMMDD_HHMMSS`` string."""
    return datetime.utcnow().strftime("%Y%m%d_%H%M%S")


def generate_download_filename(prefix: str, ext: str) -> str:
    """Build a timestamped filename suitable for browser downloads."""
    timestamp = format_timestamp_utc()
    return f"{prefix}_{timestamp}.{ext}"


def validate_pdf_extension(filename: str) -> bool:
    """Check whether a filename has a ``.pdf`` extension."""
    return filename.lower().endswith(".pdf")


def validate_file_size(
    file_bytes: bytes,
    filename: str,
    max_bytes: int = 52_428_800,
) -> None:
    """Raise ``ValueError`` if *file_bytes* exceeds *max_bytes*."""
    actual_size = len(file_bytes)
    if actual_size > max_bytes:
        raise ValueError(
            f"File '{filename}' is too large: {actual_size} bytes "
            f"(limit is {max_bytes} bytes)."
        )


def validate_upload_path(
    file_path: str,
    upload_dir: str = "data/uploads/",
) -> bool:
    """Verify that *file_path* resolves inside *upload_dir*."""
    canonical_upload = os.path.realpath(upload_dir)
    if not canonical_upload.endswith(os.sep):
        canonical_upload += os.sep

    try:
        canonical_file = os.path.realpath(file_path)
    except (ValueError, OSError):
        return False

    return canonical_file.startswith(canonical_upload)
