"""Property-based tests for utils/helpers.py.

Each test is tagged with the feature and property it validates.
"""

import os
import re
import sys
from datetime import datetime

# Ensure the project root is on the path so `utils` can be imported
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hypothesis import given, settings, strategies as st

from utils.helpers import validate_upload_path

# ---------------------------------------------------------------------------
# Property 11: Path traversal prevention
# ---------------------------------------------------------------------------

_UPLOAD_DIR = "data/uploads/"
_CANONICAL_UPLOAD = os.path.realpath(_UPLOAD_DIR)
if not _CANONICAL_UPLOAD.endswith(os.sep):
    _CANONICAL_UPLOAD += os.sep


def _path_is_outside_upload_dir(path: str) -> bool:
    """Return True when the resolved path does NOT start with the canonical
    upload directory — i.e. the path is *not* safely inside the upload dir.
    """
    try:
        canonical_file = os.path.realpath(path)
    except (ValueError, OSError):
        return True
    return not canonical_file.startswith(_CANONICAL_UPLOAD)


_path_strategy = st.one_of(
    st.text(),
    st.text(min_size=1).map(lambda s: "../../" + s),
    st.text(min_size=0).map(lambda s: "/" + s),
    st.text(min_size=0).map(lambda s: s + "\x00"),
    st.just("../etc/passwd"),
    st.just("../../secret"),
    st.just("/etc/passwd"),
    st.just("data/uploads/../../etc/shadow"),
    st.just("data/uploads/../../../tmp/evil"),
    st.just("data/uploads/\x00evil"),
)


@given(file_path=_path_strategy)
@settings(max_examples=100)
def test_validate_upload_path_rejects_traversal(file_path: str) -> None:
    """Property 11: Path traversal prevention."""
    result = validate_upload_path(file_path, upload_dir=_UPLOAD_DIR)

    if _path_is_outside_upload_dir(file_path):
        assert result is False, (
            f"validate_upload_path returned True for a path that resolves "
            f"outside the upload directory.\n"
            f"  Input path  : {file_path!r}\n"
            f"  Resolved to : {os.path.realpath(file_path)!r}\n"
            f"  Upload dir  : {_CANONICAL_UPLOAD!r}"
        )
    else:
        assert result is True, (
            f"validate_upload_path returned False for a path that resolves "
            f"*inside* the upload directory.\n"
            f"  Input path  : {file_path!r}\n"
            f"  Resolved to : {os.path.realpath(file_path)!r}\n"
            f"  Upload dir  : {_CANONICAL_UPLOAD!r}"
        )


# ---------------------------------------------------------------------------
# Property 12: File size enforcement
# ---------------------------------------------------------------------------

from utils.helpers import validate_file_size  # noqa: E402

_MAX_FILE_SIZE = 52_428_800  # 50 MiB in bytes


@given(byte_length=st.integers(min_value=_MAX_FILE_SIZE + 1, max_value=2 * _MAX_FILE_SIZE))
@settings(max_examples=100)
def test_validate_file_size_rejects_oversized(byte_length: int) -> None:
    """Property 12: File size enforcement — oversized files are rejected."""

    class _FakeBytes:
        def __init__(self, length: int) -> None:
            self._length = length

        def __len__(self) -> int:
            return self._length

    fake = _FakeBytes(byte_length)
    try:
        validate_file_size(fake, "test_file.pdf")  # type: ignore[arg-type]
    except ValueError:
        pass
    else:
        raise AssertionError(
            f"validate_file_size did NOT raise ValueError for byte_length="
            f"{byte_length} (limit is {_MAX_FILE_SIZE})."
        )


@given(byte_length=st.integers(min_value=0, max_value=_MAX_FILE_SIZE))
@settings(max_examples=100)
def test_validate_file_size_accepts_valid(byte_length: int) -> None:
    """Property 12: File size enforcement — valid-sized files are accepted."""

    class _FakeBytes:
        def __init__(self, length: int) -> None:
            self._length = length

        def __len__(self) -> int:
            return self._length

    fake = _FakeBytes(byte_length)
    try:
        validate_file_size(fake, "test_file.pdf")  # type: ignore[arg-type]
    except ValueError as exc:
        raise AssertionError(
            f"validate_file_size raised ValueError for byte_length="
            f"{byte_length} (within the {_MAX_FILE_SIZE}-byte limit): {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Property 10: Download filename timestamp format
# ---------------------------------------------------------------------------

from utils.helpers import generate_download_filename  # noqa: E402

_FILENAME_RE = re.compile(r"^.+_(\d{8})_(\d{6})\..+\Z", re.DOTALL)


@given(
    prefix=st.text(min_size=1),
    ext=st.text(min_size=1),
)
@settings(max_examples=100)
def test_generate_download_filename_timestamp_format(prefix: str, ext: str) -> None:
    """Property 10: Download filename timestamp format."""
    filename = generate_download_filename(prefix, ext)

    match = _FILENAME_RE.fullmatch(filename)
    assert match is not None, (
        f"generate_download_filename returned a filename that does not match "
        f"the expected pattern ^.+_\\d{{8}}_\\d{{6}}\\..+\\Z.\n"
        f"  prefix   : {prefix!r}\n"
        f"  ext      : {ext!r}\n"
        f"  filename : {filename!r}"
    )

    date_part = match.group(1)
    time_part = match.group(2)
    datetime_str = date_part + time_part

    try:
        datetime.strptime(datetime_str, "%Y%m%d%H%M%S")
    except ValueError as exc:
        raise AssertionError(
            f"Timestamp embedded in filename does not represent a valid UTC "
            f"datetime.\n"
            f"  prefix      : {prefix!r}\n"
            f"  ext         : {ext!r}\n"
            f"  filename    : {filename!r}\n"
            f"  date_part   : {date_part!r}\n"
            f"  time_part   : {time_part!r}\n"
            f"  parse error : {exc}"
        ) from exc
