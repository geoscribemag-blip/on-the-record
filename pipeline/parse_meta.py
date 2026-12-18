"""Metadata parser and Page-1 Q&A extractor for Kerala Legislative Assembly PDFs."""

from __future__ import annotations

import os
import re
from urllib.parse import unquote, urlparse

NOISE_KEYWORDS = (
    "question notice",
    "prorogation",
    "bulletin",
    "agenda",
    "statutory resolution",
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
    "retirement",
    "disqualification",
    "rules of procedure",
    "calendar",
    "list of business",
    "papers laid",
    "application",
    "annexure",
)


def is_legislative_noise(url_or_path: str) -> bool:
    low = unquote(url_or_path).lower()
    return any(kw in low for kw in NOISE_KEYWORDS)


def clean_pdf_text(raw: str) -> str:
    """Clean PyMuPDF/OCR soft line breaks inside Malayalam words and normalise spacing."""
    if not raw:
        return ""
    # Replace non-breaking spaces with standard space and collapse stray double spaces
    text = raw.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin Malayalam characters split across line breaks inside a word (e.g. 'സമ്മേ\nളനം')
    text = re.sub(
        r"([\u0d00-\u0d7f])\s*\n\s*([\u0d3e-\u0d4d\u0d57\u200d])",
        r"\1\2",
        text,
    )
    text = re.sub(r"\u200d\s*\n\s*([\u0d00-\u0d7f])", "\u200d" + r"\1", text)
    # Collapse excess spaces inside lines while keeping real paragraph breaks
    cleaned_lines = []
    for ln in text.split("\n"):
        ln = re.sub(r"[ \t]{2,}", " ", ln).strip()
        if ln:
            cleaned_lines.append(ln)
    return "\n".join(cleaned_lines).strip()


def _detect_type(text: str) -> str:
    lower = text.lower()
    if any(k in lower for k in ("/ans/", "/qns/", "question", "shortnotice", "answer")) or re.search(
        r"\b(?:us|sq|s|usq)[_\-]?\d{4,6}", lower
    ):
        return "Question Hour"
    if any(k in lower for k in ("calling", "call_attention", "ca_")):
        return "Calling Attention"
    if any(k in lower for k in ("submission", "sub_")):
        return "Submission"
    if any(k in lower for k in ("proceed", "edited", "unedited", "debate", "synopsis", "bill")):
        return "Proceedings"
    return "Other"


def _detect_date(text: str) -> str | None:
    # Starred/Unstarred Answer filenames first: s00031-011226-03-16.pdf (DDMMYY before session-assembly)
    m_ans = re.search(r"\b(?:us|s|u)(\d+)-(\d{2})(\d{2})(\d{2})-\d+-\d+\b", text, flags=re.IGNORECASE)
    if m_ans:
        _, dd, mm, yy = m_ans.groups()
        if 1 <= int(dd) <= 31 and 1 <= int(mm) <= 12:
            return f"20{yy}-{mm}-{dd}"
    m = re.search(r"(?<!\d)(19\d{2}|20\d{2})[-_](\d{2})[-_](\d{2})(?!\d)", text)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m = re.search(r"(?<!\d)(\d{2})[-_.](\d{2})[-_.](19\d{2}|20\d{2})(?!\d)", text)
    if m:
        dd, mm, yyyy = m.groups()
        return f"{yyyy}-{mm}-{dd}"
    m = re.search(r"\b(?:us|s|sq|usq)[_\-](\d{2})(\d{2})(\d{2})\b", text, flags=re.IGNORECASE)
    if m:
        dd, mm, yy = m.groups()
        if 1 <= int(dd) <= 31 and 1 <= int(mm) <= 12 and 18 <= int(yy) <= 35:
            return f"20{yy}-{mm}-{dd}"
    return None


def _clean_title(raw_path: str, filename: str, date_str: str | None) -> str:
    name = unquote(os.path.splitext(os.path.basename(filename or raw_path))[0])

    # Individual Answer PDF: s00031-011226-03-16 or u00001-301126-03-16
    m_ans = re.match(r"^(s|u)(\d+)-(\d{6})-(\d+)-(\d+)$", name, flags=re.IGNORECASE)
    if m_ans:
        kind, qno, _, _, _ = m_ans.groups()
        label = "Starred Answer" if kind.lower() == "s" else "Unstarred Answer"
        parts = [f"{label} No. {int(qno)}"]
        if date_str:
            parts.append(date_str)
        return " · ".join(parts)

    # Combined Question PDF: s_011226(31-60) or us_301126(1-317)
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
    return cleaned or "Assembly Proceeding"


def parse_path(url_or_path: str) -> dict:
    """Parse assembly, session, proceeding type, date, title, and shard_id."""
    parsed = urlparse(url_or_path)
    path = unquote(parsed.path if parsed.scheme else url_or_path)
    filename = os.path.basename(path)

    # Check ans/ filename pattern: s00031-011226-03-16 (session-assembly at end)
    m_ans = re.match(r"^(s|u)(\d+)-(\d{6})-(\d+)-(\d+)", filename, flags=re.IGNORECASE)

    assembly = None
    session = None
    q_number = None

    assembly_match = re.search(r"(\d+)\s*kla", path, flags=re.IGNORECASE)
    if assembly_match:
        assembly = int(assembly_match.group(1))
    elif m_ans:
        assembly = int(m_ans.group(5))

    for pat in (
        r"session[_\-\s]*(\d+)",
        r"\bkla[_\-\s]*(\d+)[a-z]*[_\-\s]*ses",
        r"(\d+)(?:st|nd|rd|th)?[_\-\s]*ses(?:sion)?",
    ):
        m = re.search(pat, path, flags=re.IGNORECASE)
        if m:
            session = int(m.group(1))
            break
    if session is None and m_ans:
        session = int(m_ans.group(4))
    if m_ans:
        q_number = f"{m_ans.group(1).upper()}-{int(m_ans.group(2))}"

    dir_part = os.path.dirname(path)
    doc_type = _detect_type(dir_part)
    if doc_type == "Other":
        doc_type = _detect_type(filename)

    date_str = _detect_date(path)
    title = _clean_title(path, filename, date_str)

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
        "q_number": q_number,
        "minister": None,
        "asked_by": None,
        "shard_id": shard_id,
    }


def enrich_meta_from_page1(page1_text: str, meta: dict) -> dict:
    """Extract clean Malayalam Subject Title, Minister, Portfolio, and Asking MLAs from Page 1."""
    if not page1_text:
        return meta
    lines = [ln.strip() for ln in page1_text.splitlines() if ln.strip()]
    updated = dict(meta)

    # Extract Subject between 'മറുപടിയ്ക്ക്' and 'ചോദ്യം ഉന്നയിച്ച' (or '(എ)' if Short Notice)
    subj_parts = []
    in_subj = False
    for ln in lines[:20]:
        if "മറുപടിയ്ക്ക്" in ln:
            # Check if subject starts on the same line after 'മറുപടിയ്ക്ക്'
            after = ln.split("മറുപടിയ്ക്ക്", 1)[1].strip(" :-")
            if after:
                subj_parts.append(after)
            in_subj = True
            continue
        if in_subj:
            if (
                "ചോദ്യം ഉന്നയിച്ച" in ln
                or "മറുപടി നൽകിയ" in ln
                or re.match(r"^(?:\(?\s*(?:എ|a)\s*\)|[0-9]+\.)", ln, flags=re.IGNORECASE)
            ):
                break
            subj_parts.append(ln)

    subject = clean_pdf_text(" ".join(subj_parts)).strip(" :-.")
    if subject and 3 <= len(subject) <= 140:
        qtag = meta.get("q_number")
        if qtag:
            updated["title"] = f"{subject} ({qtag})"
        elif "ShortNotice" in (meta.get("title") or "") or "അടിയന്തര ചോദ്യം" in page1_text[:250]:
            m_sn = re.search(r"No\.?\s*(\d+)", meta.get("title") or "", flags=re.IGNORECASE)
            sn_tag = f"അടിയന്തര ചോദ്യം #{m_sn.group(1)}" if m_sn else "അടിയന്തര ചോദ്യം"
            updated["title"] = f"{subject} ({sn_tag})"
        else:
            updated["title"] = subject

    # Extract Minister & Portfolio after 'മറുപടി നൽകിയ മന്ത്രി'
    minister_lines = []
    in_min = False
    for ln in lines[:35]:
        if "മറുപടി നൽകിയ മന്ത്രി" in ln:
            after = ln.split("മറുപടി നൽകിയ മന്ത്രി", 1)[1].strip(" :-")
            if after:
                minister_lines.append(after)
            in_min = True
            continue
        if in_min:
            if re.match(r"^(?:\(?\s*(?:എ|a)\s*\)|മറുപടി\s*:)", ln, flags=re.IGNORECASE):
                break
            minister_lines.append(ln)
            if len(minister_lines) >= 2 and ln.endswith(")"):
                break
            if len(minister_lines) >= 3:
                break
    if minister_lines:
        updated["minister"] = re.sub(r"\s+", " ", " ".join(minister_lines)).strip()

    # Extract date from DD-MM-YYYY-ല്‍ മറുപടിയ്ക്ക് if missing
    if not updated.get("date"):
        m_dt = re.search(r"(\d{2})[-/.](\d{2})[-/.](\d{4})", page1_text[:300])
        if m_dt:
            dd, mm, yyyy = m_dt.groups()
            updated["date"] = f"{yyyy}-{mm}-{dd}"

    return updated


def shard_label(shard_id: str, assembly: int | None, session: int | None) -> str:
    if assembly and session:
        return f"{assembly}th KLA · Session {session}"
    if assembly:
        return f"{assembly}th KLA · General"
    return "Assembly Archive"
