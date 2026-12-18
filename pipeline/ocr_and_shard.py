"""Hybrid Unicode PDF Extractor + Malayalam OCR fallback & Incremental Sharding."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import pymupdf
import pytesseract
import requests
from PIL import Image, ImageOps

from parse_meta import (
    clean_pdf_text,
    enrich_meta_from_page1,
    is_legislative_noise,
    parse_path,
    shard_label,
)

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "pipeline" / "config.json"
STATE_DIR = ROOT / "state"
CACHE_DIR = STATE_DIR / "ocr_cache"
DROP_DIR = ROOT / "drop"
SITE_DATA_DIR = ROOT / "site" / "data"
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


def save_compact_json(path: Path, data) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    path.write_text(raw, encoding="utf-8")
    return path.stat().st_size


def is_clean_unicode_page(raw_text: str) -> bool:
    """Detect whether PyMuPDF extracted genuine Unicode Malayalam/English without glyph corruption."""
    if not raw_text or len(raw_text.strip()) < 30:
        return False

    # Check for Private Use Area / legacy font garbage
    pua_chars = sum(1 for c in raw_text if 0xE000 <= ord(c) <= 0xF8FF or ord(c) == 0xFFFD)
    if pua_chars > 3:
        return False

    # Detect Kerala legacy typeset doubled-consonant corruption like 'കകേരള', 'സസക്രട്ടറി', 'ഫഫെബ്രുവരി'
    doubled_glyphs = len(re.findall(r"([\u0d15-\u0d39])\1[\u0d3e-\u0d4c]", raw_text))
    # Modern clean Unicode has <= 1 natural geminate+vowel like 'ക്കേ' NO (virama comes between geminates: 'ക്ക്+എ'),
    # whereas direct consonant-consonant-vowel repetition like 'കകേ' / 'സസ' indicates broken PDF font mapping!
    if doubled_glyphs >= 4:
        return False

    ml_chars = sum(1 for c in raw_text if 0x0D00 <= ord(c) <= 0x0D7F)
    ascii_alnum = sum(1 for c in raw_text if c.isascii() and c.isalnum())
    return (ml_chars + ascii_alnum) >= 25


def ocr_image_with_confidence(img: Image.Image, lang: str) -> tuple[str, float]:
    gray = ImageOps.autocontrast(img.convert("L"), cutoff=1)
    data = pytesseract.image_to_data(gray, lang=lang, output_type=pytesseract.Output.DICT)
    confs: list[float] = []
    lines: dict[tuple[int, int, int], list[str]] = {}

    for i in range(len(data["text"])):
        txt = (data["text"][i] or "").strip()
        try:
            conf = float(data["conf"][i])
        except (ValueError, TypeError):
            conf = -1.0
        if conf > -1:
            confs.append(conf)
        if txt:
            key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
            lines.setdefault(key, []).append(txt)

    page_text = clean_pdf_text("\n".join(" ".join(words) for _, words in sorted(lines.items())))
    mean_conf = round(sum(confs) / len(confs), 2) if confs else 0.0
    return page_text, mean_conf


def extract_pdf_pages(pdf_path: Path, max_pages: int, dpi: int, lang: str) -> tuple[list[dict], int, int]:
    """Use crisp native Unicode when clean; fall back to Tesseract OCR only on scanned/corrupt pages."""
    doc = pymupdf.open(str(pdf_path))
    total_pdf_pages = len(doc)
    limit = min(total_pdf_pages, max_pages)
    zoom = dpi / 72.0
    mat = pymupdf.Matrix(zoom, zoom)

    pages: list[dict] = []
    ocr_pages_count = 0

    for idx in range(limit):
        page = doc.load_page(idx)
        raw = page.get_text("text") or ""
        if is_clean_unicode_page(raw):
            pages.append(
                {
                    "n": idx + 1,
                    "text": clean_pdf_text(raw),
                    "confidence": 99.0,
                    "method": "unicode",
                }
            )
        else:
            pix = page.get_pixmap(matrix=mat, colorspace=pymupdf.csGRAY, alpha=False)
            img = Image.frombytes("L", [pix.width, pix.height], pix.samples)
            text, conf = ocr_image_with_confidence(img, lang)
            ocr_pages_count += 1
            pages.append(
                {
                    "n": idx + 1,
                    "text": text,
                    "confidence": conf,
                    "method": "ocr",
                }
            )

    doc.close()
    return pages, total_pdf_pages, ocr_pages_count


def rebuild_shards(touched_shards: set[str], rebuild_all: bool, low_conf_thresh: float) -> dict:
    SITE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = SITE_DATA_DIR / "manifest.json"
    if not manifest_path.exists():
        rebuild_all = True

    by_shard: dict[str, list[dict]] = {}
    all_records: list[dict] = []

    for cache_file in sorted(CACHE_DIR.glob("*.json")):
        rec = load_json(cache_file, None)
        if not rec or not rec.get("pages"):
            continue
        url = rec.get("url", "")
        if is_legislative_noise(url):
            continue
        meta = rec.get("meta") or parse_path(url)
        if meta.get("type") == "Other":
            continue

        # Enrich metadata cleanly from page 1 if not already enriched
        if rec["pages"] and (not meta.get("minister") or "ShortNotice" in (meta.get("title") or "") or meta.get("q_number")):
            meta = enrich_meta_from_page1(rec["pages"][0].get("text", ""), meta)

        sid = meta.get("shard_id") or parse_path(url)["shard_id"]
        pages = rec["pages"]
        confs = [p.get("confidence", 0.0) for p in pages]
        mean_conf = round(sum(confs) / len(confs), 2) if confs else 0.0

        norm = {
            "id": rec.get("cache_key") or cache_file.stem,
            "url": url,
            "title": meta.get("title") or cache_file.stem,
            "minister": meta.get("minister"),
            "q_number": meta.get("q_number"),
            "date": meta.get("date"),
            "type": meta.get("type") or "Question Hour",
            "assembly": meta.get("assembly"),
            "session": meta.get("session"),
            "shard_id": sid,
            "page_count": len(pages),
            "mean_confidence": mean_conf,
            "pages": [
                {
                    "n": int(p.get("n", i + 1)),
                    "text": p.get("text", ""),
                    "confidence": float(p.get("confidence", 0.0)),
                    "method": p.get("method", "ocr"),
                }
                for i, p in enumerate(pages)
            ],
        }
        all_records.append(norm)
        by_shard.setdefault(sid, []).append(norm)

    # Remove stale shard files that no longer have records
    valid_files = {f"{sid}.json" for sid in by_shard} | {"manifest.json", "health.json"}
    for existing in SITE_DATA_DIR.glob("*.json"):
        if existing.name not in valid_files:
            existing.unlink(missing_ok=True)

    target_shards = set(by_shard.keys()) if rebuild_all else (touched_shards & set(by_shard.keys()))
    shard_summaries: list[dict] = []

    for sid, docs in sorted(by_shard.items()):
        docs.sort(key=lambda d: (d.get("date") or "", d.get("title") or ""), reverse=True)
        assembly = next((d["assembly"] for d in docs if d.get("assembly")), None)
        session = next((d["session"] for d in docs if d.get("session")), None)
        label = shard_label(sid, assembly, session)
        types = sorted({d["type"] for d in docs if d.get("type")})
        total_pages = sum(d["page_count"] for d in docs)
        all_page_confs = [p["confidence"] for d in docs for p in d["pages"]]
        shard_conf = round(sum(all_page_confs) / len(all_page_confs), 2) if all_page_confs else 0.0

        shard_file = f"{sid}.json"
        out_file = SITE_DATA_DIR / shard_file
        if sid in target_shards or not out_file.exists():
            payload = {
                "shard_id": sid,
                "label": label,
                "assembly": assembly,
                "session": session,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "doc_count": len(docs),
                "page_count": total_pages,
                "docs": docs,
            }
            size_bytes = save_compact_json(out_file, payload)
        else:
            size_bytes = out_file.stat().st_size

        shard_summaries.append(
            {
                "id": sid,
                "file": shard_file,
                "label": label,
                "assembly": assembly,
                "session": session,
                "types": types,
                "doc_count": len(docs),
                "page_count": total_pages,
                "size_bytes": size_bytes,
                "mean_confidence": shard_conf,
            }
        )

    total_docs = len(all_records)
    total_pages = sum(d["page_count"] for d in all_records)
    all_confs = [p["confidence"] for d in all_records for p in d["pages"]]
    global_conf = round(sum(all_confs) / len(all_confs), 2) if all_confs else 0.0
    low_conf_pages = sum(1 for c in all_confs if c < low_conf_thresh)
    low_conf_pct = round((low_conf_pages / len(all_confs)) * 100, 1) if all_confs else 0.0

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_docs": total_docs,
        "total_pages": total_pages,
        "mean_confidence": global_conf,
        "low_confidence_threshold": low_conf_thresh,
        "low_confidence_pages": low_conf_pages,
        "low_confidence_page_pct": low_conf_pct,
        "shards": shard_summaries,
    }
    save_json(manifest_path, manifest)
    print(f"[shard] docs={total_docs} pages={total_pages} mean_conf={global_conf}% low_pages={low_conf_pages}")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--page-budget", type=int, default=0)
    parser.add_argument("--max-pdfs", type=int, default=45)
    parser.add_argument("--rebuild-all", action="store_true")
    args = parser.parse_args()

    config = load_json(CONFIG_PATH, {})
    health = load_json(HEALTH_PATH, {})
    processed: list[str] = load_json(PROCESSED_PATH, [])
    processed_set = set(processed)
    queue: list[str] = load_json(QUEUE_PATH, [])

    budget = args.page_budget if args.page_budget > 0 else int(config.get("page_budget", 300))
    dpi = int(config.get("ocr_dpi", 300))
    lang = config.get("ocr_lang", "mal+eng")
    delay = float(config.get("delay_seconds", 1.2))
    ua = config.get("user_agent", "NavarekhaOnTheRecord/1.0 (+https://navarekha.in)")
    low_thresh = float(config.get("low_confidence_threshold", 70))

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": ua})

    targets: list[tuple[str, Path | None]] = []
    if DROP_DIR.exists():
        for pdf in sorted(DROP_DIR.glob("*.pdf")):
            rel_id = f"drop/{pdf.name}"
            if rel_id not in processed_set:
                targets.append((rel_id, pdf))
    for u in queue:
        if u not in processed_set and not is_legislative_noise(u):
            targets.append((u, None))

    pages_done = 0
    ocr_pages_done = 0
    pdfs_done = 0
    touched_shards: set[str] = set()
    run_errors: list[dict] = []
    remaining_queue: list[str] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir_path = Path(tmpdir)
        stop = False

        for idx, (source_id, local_path) in enumerate(targets):
            if stop or pdfs_done >= args.max_pdfs:
                if local_path is None:
                    remaining_queue.append(source_id)
                continue

            meta = parse_path(source_id)
            cache_key = hashlib.sha1(source_id.encode("utf-8")).hexdigest()[:16]
            out_path = CACHE_DIR / f"{cache_key}.json"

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

                remaining_budget = max(1, budget - pages_done)
                pages, total_pdf_pages, used_ocr = extract_pdf_pages(
                    pdf_file, max_pages=remaining_budget, dpi=dpi, lang=lang
                )

                if pages:
                    meta = enrich_meta_from_page1(pages[0]["text"], meta)

                mean_conf = round(sum(p["confidence"] for p in pages) / len(pages), 2) if pages else 0.0
                low_pages = sum(1 for p in pages if p["confidence"] < low_thresh)
                record = {
                    "url": source_id,
                    "cache_key": cache_key,
                    "ocr_dpi": dpi,
                    "ocr_lang": lang,
                    "processed_at": datetime.now(timezone.utc).isoformat(),
                    "meta": meta,
                    "total_pdf_pages": total_pdf_pages,
                    "pages_ocr_processed": len(pages),
                    "partial": len(pages) < total_pdf_pages,
                    "mean_confidence": mean_conf,
                    "low_confidence_pages": low_pages,
                    "pages": pages,
                }
                save_json(out_path, record)

                if source_id not in processed_set:
                    processed.append(source_id)
                    processed_set.add(source_id)

                pages_done += len(pages)
                ocr_pages_done += used_ocr
                pdfs_done += 1
                touched_shards.add(meta["shard_id"])
                print(
                    f"[extract] OK {meta['title']} ({meta['shard_id']}) -> "
                    f"{len(pages)}/{total_pdf_pages}p (ocr={used_ocr}p, conf={mean_conf}%)"
                )
                if pages_done >= budget:
                    stop = True

            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                run_errors.append({"url": source_id, "error": err_msg})
                print(f"[extract] ERROR {source_id} -> {err_msg}", file=sys.stderr)

    manifest = rebuild_shards(touched_shards, rebuild_all=args.rebuild_all, low_conf_thresh=low_thresh)

    now_iso = datetime.now(timezone.utc).isoformat()
    alarms = health.get("alarms", {})
    alarms["ocr_poor"] = bool(manifest["total_pages"] > 0 and manifest["mean_confidence"] < low_thresh)
    alarms["schedule_stale"] = False

    health.update(
        {
            "last_run_at": now_iso,
            "last_successful_run": now_iso if (manifest["total_docs"] > 0 or pdfs_done > 0) else health.get("last_successful_run"),
            "page_budget": budget,
            "pages_ocrd_last_run": ocr_pages_done,
            "pages_indexed_last_run": pages_done,
            "pdfs_processed_last_run": pdfs_done,
            "queue_remaining": len(remaining_queue),
            "total_docs_indexed": manifest["total_docs"],
            "total_pages_indexed": manifest["total_pages"],
            "mean_ocr_confidence": manifest["mean_confidence"],
            "low_confidence_page_pct": manifest["low_confidence_page_pct"],
            "run_errors": run_errors,
            "alarms": alarms,
        }
    )

    save_json(PROCESSED_PATH, processed)
    save_json(QUEUE_PATH, remaining_queue)
    save_json(HEALTH_PATH, health)
    save_json(SITE_DATA_DIR / "health.json", health)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
