"""Metadata parser for Kerala Legislative Assembly PDF paths and filenames."""

from __future__ import annotations

import os
import re
from urllib.parse import unquote, urlparse


def _clean_title(raw: str) -> str:
    name = unquote(raw)
    name = os.path.splitext(os.path.basename(name))[0]
    name = re.sub(r"[_+]+", " ", name)
    name = re.sub(r"\s+", " ", name).strip(" -_")
    return name or "Untitled Proceeding"


def _detect_type(text: str) -> str:
    lower = text.lower()
    if "question" in lower or "sq_" in lower or "usq_" in lower or "star" in lower:
        return "Question Hour"
    if "calling" in lower or "call_attention" in lower or "ca_" in lower:
        return "Calling Attention"
    if "submission" in lower or "sub_" in lower:
        return "Submission"
    return "Other"


def _detect_date(text: str) -> str | None:
    m = re.search(r"(\d{4}[-_]\d{2}[-_]\d{2})", text)
    if m:
        return m.group(1).replace("_", "-")
    m = re.search(r"(\d{2}[-_.]\d{2}[-_.]\d{4})", text)
    if m:
        return m.group(1).replace("_", "-").replace(".", "-")
    return None


def parse_path(url_or_path: str) -> dict:
    """Parse assembly, session, proceeding type, date, and title from URL path or filename."""
    parsed = urlparse(url_or_path)
    path = unquote(parsed.path if parsed.scheme else url_or_path)
    filename = os.path.basename(path)

    # Assembly number e.g. 14kla, 15kla, 16kla
    assembly_match = re.search(r"(\d+)\s*kla", path, flags=re.IGNORECASE)
    assembly = int(assembly_match.group(1)) if assembly_match else None

    # Session number e.g. session_2, session-12, session2
    session_match = re.search(r"session[_\-\s]*(\d+)", path, flags=re.IGNORECASE)
    if not session_match:
        session_match = re.search(r"\bsess?[_\-\s]*(\d+)\b", filename, flags=re.IGNORECASE)
    session = int(session_match.group(1)) if session_match else None

    # Type from directory path first, then fall back to filename
    dir_part = os.path.dirname(path)
    doc_type = _detect_type(dir_part)
    if doc_type == "Other":
        doc_type = _detect_type(filename)

    return {
        "assembly": assembly,
        "session": session,
        "type": doc_type,
        "date": _detect_date(path),
        "title": _clean_title(filename or path),
    }
