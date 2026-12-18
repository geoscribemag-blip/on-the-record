"""Step 2 (Phase 1): Download up to 3 PDFs (or drop/ PDFs) and run Malayalam OCR probe."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import fitz  # PyMuPDF
import pytesseract
import requests
from PIL import Image

from parse_meta import parse_path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "pipeline" / "config.json"
STATE_DIR = ROOT / "state"
CACHE_DIR = STATE_DIR / "ocr_cache"
DROP_DIR = ROOT / "drop"
HEALTH_PATH = STATE_DIR / "health.json"
PROCESSED_PATH = STATE_DIR / "processed.json"
QUEUE_PATH = STATE_DIR / "queue.json"


def load_json(path: Path, default):
    if not path.exists():
        return default
    try:
        text = path.read_text(encoding="utf-8").strip()
        return json.loads(text) if text else default
    except Exception:
        return default


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def ocr_image_with_confidence(img: Image.Image, lang: str) -> tuple[str, float]:
    data = pytesseract.image_to_data(img, lang=lang, output_type=pytesseract.Output.DICT)
    confs: list[float] = []
    lines: dict[tuple[int, int, int], list[str]] = {}

    n = len(data["text"])
    for i in range(n):
        txt = (data["text"][i] or "").strip()
        try:
            conf = float(data["conf"][i])
        except (ValueError, TypeError):
            conf = -1.0
        if conf > -1:
            confs.append(conf)
        if txt:
            key = (
                int(data["block_num"][i]),
                int(data["par_num"][i]),
                int(data["line_num"][i]),
            )
            lines.setdefault(key, []).append(txt)

    text_lines = [" ".join(words) for _, words in sorted(lines.items())]
    page_text = "\n".join(text_lines).strip()
    mean_conf = round(sum(confs) / len(confs), 2) if confs else 0.0
    return page_text, mean_conf


def ocr_pdf_file(pdf_path: Path, dpi: int, lang: str, page_cap: int) -> dict:
    doc = fitz.open(str(pdf_path))
    total_pages = len(doc)
    limit = min(total_pages, page_cap)
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    pages: list[dict] = []
    for idx in range(limit):
        page = doc.load_page(idx)
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        text, conf = ocr_image_with_confidence(img, lang)
        pages.append({"n": idx + 1, "text": text, "confidence": conf})

    doc.close()
    mean_conf = round(sum(p["confidence"] for p in pages) / len(pages), 2) if pages else 0.0
    return {
        "total_pdf_pages": total_pages,
        "pages_ocr_processed": len(pages),
        "mean_confidence": mean_conf,
        "pages": pages,
    }


def main() -> int:
    config = load_json(CONFIG_PATH, {})
    health = load_json(HEALTH_PATH, {})
    processed: list[str] = load_json(PROCESSED_PATH, [])
    processed_set = set(processed)
    queue: list[str] = load_json(QUEUE_PATH, [])

    ua = config.get("user_agent", "NavarekhaOnTheRecord/0.1 (+https://navarekha.in)")
    delay = float(config.get("delay_seconds", 5))
    limit = int(config.get("probe_pdf_limit", 3))
    page_cap = int(config.get("probe_page_cap", 30))
    dpi = int(config.get("ocr_dpi", 300))
    lang = config.get("ocr_lang", "mal+eng")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": ua})

    # Prefer remote queue items; fall back to any manual PDFs placed in drop/
    targets: list[tuple[str, Path | None]] = []
    for u in queue[:limit]:
        targets.append((u, None))

    if not targets and DROP_DIR.exists():
        for pdf in sorted(DROP_DIR.glob("*.pdf"))[:limit]:
            rel_id = f"drop/{pdf.name}"
            if rel_id not in processed_set:
                targets.append((rel_id, pdf))

    probe_results: list[dict] = []
    probe_errors: list[dict] = []

    if not targets:
        print("[ocr_probe] No queued remote URLs and no unprocessed drop/*.pdf files.")
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_dir_path = Path(tmpdir)
            for idx, (source_id, local_path) in enumerate(targets):
                meta = parse_path(source_id)
                cache_key = hashlib.sha1(source_id.encode("utf-8")).hexdigest()[:16]
                out_path = CACHE_DIR / f"{cache_key}.json"
                t0 = time.monotonic()

                try:
                    if local_path is not None:
                        pdf_file = local_path
                    else:
                        if idx > 0:
                            time.sleep(delay)
                        r = session.get(source_id, timeout=60, stream=True)
                        r.raise_for_status()
                        pdf_file = tmp_dir_path / f"{cache_key}.pdf"
                        with open(pdf_file, "wb") as f:
                            for chunk in r.iter_content(chunk_size=65536):
                                if chunk:
                                    f.write(chunk)

                    ocr_data = ocr_pdf_file(pdf_file, dpi=dpi, lang=lang, page_cap=page_cap)
                    elapsed_s = round(time.monotonic() - t0, 2)

                    record = {
                        "url": source_id,
                        "cache_key": cache_key,
                        "ocr_dpi": dpi,
                        "ocr_lang": lang,
                        "processed_at": datetime.now(timezone.utc).isoformat(),
                        "meta": meta,
                        **ocr_data,
                    }
                    save_json(out_path, record)

                    if source_id not in processed_set:
                        processed.append(source_id)
                        processed_set.add(source_id)

                    probe_results.append(
                        {
                            "url": source_id,
                            "cache_file": f"state/ocr_cache/{cache_key}.json",
                            "title": meta.get("title"),
                            "type": meta.get("type"),
                            "assembly": meta.get("assembly"),
                            "session": meta.get("session"),
                            "pages_processed": ocr_data["pages_ocr_processed"],
                            "total_pdf_pages": ocr_data["total_pdf_pages"],
                            "mean_confidence": ocr_data["mean_confidence"],
                            "elapsed_seconds": elapsed_s,
                        }
                    )
                    print(
                        f"[ocr_probe] OK {source_id} -> pages={ocr_data['pages_ocr_processed']}/"
                        f"{ocr_data['total_pdf_pages']} conf={ocr_data['mean_confidence']} ({elapsed_s}s)"
                    )
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    probe_errors.append({"url": source_id, "error": err_msg})
                    print(f"[ocr_probe] FAIL {source_id} -> {err_msg}", file=sys.stderr)

    health["ocr_probe"] = {
        "ran_at": datetime.now(timezone.utc).isoformat(),
        "dpi": dpi,
        "lang": lang,
        "results": probe_results,
        "errors": probe_errors,
    }
    save_json(PROCESSED_PATH, processed)
    save_json(HEALTH_PATH, health)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
