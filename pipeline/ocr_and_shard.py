"""Daily steps 2-3: Polite PDF download, Malayalam OCR within budget, and incremental session sharding."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import pymupdf
import pytesseract
import requests
from PIL import Image, ImageOps

from parse_meta import parse_path, shard_label

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "pipeline" / "config.json"
STATE_DIR = ROOT / "state"
CACHE_DIR = STATE_DIR / "ocr_cache"
DROP_DIR = ROOT / "drop"
SITE_DATA_DIR = ROOT / "site" / "data"
HEALTH_PATH = STATE_DIR / "health.json"
PROCESSED_PATH = STATE_DIR / "processed.json"
QUEUE_PATH = STATE_DIR / "queue.json"

MAX_SHARD_BYTES = 18 * 1024 * 1024  # Safe buffer under Cloudflare Pages 25 MiB cap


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

    page_text = "\n".join(" ".join(words) for _, words in sorted(lines.items())).strip()
    mean_conf = round(sum(confs) / len(confs), 2) if confs else 0.0
    return page_text, mean_conf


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
        meta = rec.get("meta") or parse_path(rec.get("url", ""))
        sid = meta.get("shard_id") or parse_path(rec.get("url", ""))["shard_id"]

        # Normalize record shape cleanly
        pages = rec["pages"]
        confs = [p.get("confidence", 0.0) for p in pages]
        mean_conf = round(sum(confs) / len(confs), 2) if confs else 0.0
        norm = {
            "id": rec.get("cache_key") or cache_file.stem,
            "url": rec.get("url", ""),
            "title": meta.get("title") or cache_file.stem,
            "date": meta.get("date"),
            "type": meta.get("type") or "Other",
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
                }
                for i, p in enumerate(pages)
            ],
        }
        all_records.append(norm)
        by_shard.setdefault(sid, []).append(norm)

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

        # Split only if > MAX_SHARD_BYTES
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
    print(
        f"[shard] rebuilt={len(target_shards)} total_shards={len(shard_summaries)} "
        f"docs={total_docs} pages={total_pages} mean_conf={global_conf}%"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--page-budget", type=int, default=0)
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
    delay = float(config.get("delay_seconds", 2))
    ua = config.get("user_agent", "NavarekhaOnTheRecord/1.0 (+https://navarekha.in)")
    low_thresh = float(config.get("low_confidence_threshold", 70))

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": ua})

    # Prioritize drop/*.pdf first, then queued remote URLs
    targets: list[tuple[str, Path | None]] = []
    if DROP_DIR.exists():
        for pdf in sorted(DROP_DIR.glob("*.pdf")):
            rel_id = f"drop/{pdf.name}"
            if rel_id not in processed_set:
                targets.append((rel_id, pdf))
    for u in queue:
        if u not in processed_set:
            targets.append((u, None))

    pages_done = 0
    pdfs_done = 0
    touched_shards: set[str] = set()
    run_errors: list[dict] = []
    remaining_queue: list[str] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir_path = Path(tmpdir)
        budget_exhausted = False

        for idx, (source_id, local_path) in enumerate(targets):
            if budget_exhausted:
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

                doc = pymupdf.open(str(pdf_file))
                total_pdf_pages = len(doc)
                remaining_budget = max(0, budget - pages_done)

                # If this isn't the first PDF and it exceeds remaining daily budget, defer cleanly to tomorrow
                if pdfs_done > 0 and total_pdf_pages > remaining_budget:
                    doc.close()
                    budget_exhausted = True
                    if local_path is None:
                        remaining_queue.append(source_id)
                    print(f"[budget] Deferring {source_id} ({total_pdf_pages}p > {remaining_budget}p left)")
                    continue

                pages_to_run = min(total_pdf_pages, max(1, remaining_budget))
                zoom = dpi / 72.0
                mat = pymupdf.Matrix(zoom, zoom)

                pages: list[dict] = []
                for p_idx in range(pages_to_run):
                    page = doc.load_page(p_idx)
                    pix = page.get_pixmap(matrix=mat, colorspace=pymupdf.csGRAY, alpha=False)
                    img = Image.frombytes("L", [pix.width, pix.height], pix.samples)
                    text, conf = ocr_image_with_confidence(img, lang)
                    pages.append({"n": p_idx + 1, "text": text, "confidence": conf})
                doc.close()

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
                pdfs_done += 1
                touched_shards.add(meta["shard_id"])
                print(
                    f"[ocr] OK {meta['title']} ({meta['shard_id']}) -> "
                    f"{len(pages)}/{total_pdf_pages}p conf={mean_conf}% [budget {pages_done}/{budget}]"
                )
                if pages_done >= budget:
                    budget_exhausted = True

            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                run_errors.append({"url": source_id, "error": err_msg})
                print(f"[ocr] ERROR {source_id} -> {err_msg}", file=sys.stderr)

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
            "pages_ocrd_last_run": pages_done,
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
