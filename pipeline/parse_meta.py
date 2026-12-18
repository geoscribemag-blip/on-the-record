"""Metadata parser and shard helper for Kerala Legislative Assembly PDFs."""

from __future__ import annotations

import os
import re
from urllib.parse import unquote, urlparse

NOISE_KEYWORDS = (
    "media pass",
    "madhyamangalkkulla",
    "instructions to media",
    "calicut",
    "upanyasam",
    "parttime",
    "k-lamps",
    "klamps",
    "arivoram",
    "contract workers",
    "prorogation",
    "retirement",
    "disqualification",
    "rules of procedure",
)


def is_legislative_noise(url_or_path: str) -> bool:
    low = unquote(url_or_path).lower()
    return any(kw in low for kw in NOISE_KEYWORDS)


def _detect_type(text: str) -> str:
    lower = text.lower()
    if any(k in lower for k in ("/qns/", "question", "shortnotice", "answer")) or re.search(
        r"\b(?:us|sq|s|usq)[_\-]?\d{4,6}", lower
    ):
        return "Question Hour"
    if any(k in lower for k in ("calling", "call_attention", "ca_")):
        return "Calling Attention"
    if any(k in lower for k in ("submission", "sub_")):
        return "Submission"
    if any(k in lower for k in ("proceed", "edited", "unedited", "debate", "synopsis", "bulletin", "bill", "resolution")):
        return "Proceedings"
    return "Other"


def _detect_date(text: str) -> str | None:
    m = re.search(r"(\d{4}[-_]\d{2}[-_]\d{2})", text)
    if m:
        return m.group(1).replace("_", "-")
    m = re.search(r"(\d{2})[-_.](\d{2})[-_.](\d{4})", text)
    if m:
        dd, mm, yyyy = m.groups()
        return f"{yyyy}-{mm}-{dd}"
    # Niyamasabha DDMMYY pattern like s_011226(31-60).pdf -> 2026-12-01
    m = re.search(r"\b(?:us|s|sq|usq)[_\-]?(\d{2})(\d{2})(\d{2})\b", text, flags=re.IGNORECASE)
    if m:
        dd, mm, yy = m.groups()
        if 1 <= int(dd) <= 31 and 1 <= int(mm) <= 12:
            return f"20{yy}-{mm}-{dd}"
    return None


def _clean_title(raw_path: str, filename: str, doc_type: str, date_str: str | None) -> str:
    name = unquote(os.path.splitext(os.path.basename(filename or raw_path))[0])
    # Starred / Unstarred Question PDF naming: s_011226(31-60) or us_301126(1-317)
    m_q = re.match(r"^(us|s|usq|sq)[_\-]?(\d{6})(.*)$", name, flags=re.IGNORECASE)
    if m_q:
        prefix, _, rest = m_q.groups()
        label = "Unstarred Questions" if prefix.lower().startswith("u") else "Starred Questions"
        qrange = re.sub(r"[()_]+", " ", rest).strip()
        parts = [label]
        if date_str:
            parts.append(date_str)
        if qrange:
            parts.append(f"(Q. {qrange})")
        return " · ".join(parts)

    cleaned = re.sub(r"[_+]+", " ", name)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -_")
    return cleaned or "Untitled Proceeding"


def parse_path(url_or_path: str) -> dict:
    """Parse assembly, session, proceeding type, date, title, and shard_id."""
    parsed = urlparse(url_or_path)
    path = unquote(parsed.path if parsed.scheme else url_or_path)
    filename = os.path.basename(path)

    # Assembly number e.g. 16kla, 15kla, 14kla
    assembly_match = re.search(r"(\d+)\s*kla", path, flags=re.IGNORECASE)
    assembly = int(assembly_match.group(1)) if assembly_match else None

    # Session number: session_3, Session-12, 16kla_3ses, 3rd session
    session = None
    for pat in (
        r"session[_\-\s]*(\d+)",
        r"\bkla[_\-\s]*(\d+)[a-z]*[_\-\s]*ses",
        r"(\d+)(?:st|nd|rd|th)?[_\-\s]*ses(?:sion)?",
    ):
        m = re.search(pat, path, flags=re.IGNORECASE)
        if m:
            session = int(m.group(1))
            break

    # Type from path first, then filename
    dir_part = os.path.dirname(path)
    doc_type = _detect_type(dir_part)
    if doc_type == "Other":
        doc_type = _detect_type(filename)

    date_str = _detect_date(path)
    title = _clean_title(path, filename, doc_type, date_str)

    if assembly and session:
        shard_id = f"{assembly}kla_s{session}"
    elif assembly:
        shard_id = f"{assembly}kla_general"
    else:
        shard_id = "manual_misc"

    return {
        "assembly": assembly,
        "session": session,
        "type": doc_type,
        "date": date_str,
        "title": title,
        "shard_id": shard_id,
    }


def shard_label(shard_id: str, assembly: int | None, session: int | None) -> str:
    if assembly and session:
        return f"{assembly}th KLA · Session {session}"
    if assembly:
        return f"{assembly}th KLA · General"
    return "Manual Drops & Archive"
