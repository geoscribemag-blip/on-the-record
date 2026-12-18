"""Daily step 1: Check Assembly site reachability and collect prioritized Q&A Answer & Proceedings URLs."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from parse_meta import is_legislative_noise, parse_path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "pipeline" / "config.json"
STATE_DIR = ROOT / "state"
HEALTH_PATH = STATE_DIR / "health.json"
PROCESSED_PATH = STATE_DIR / "processed.json"
QUEUE_PATH = STATE_DIR / "queue.json"

FOLLOW_KEYWORDS = (
    "qns/html",
    "ans",
    "s_",
    "u_",
    "us_",
    "kla",
    "session",
    "proceed",
    "question",
    "calling",
    "submis",
    "answer",
    "edited",
    "unedited",
)
MAX_DEEP_PAGES = 45
REQUEST_TIMEOUT = 30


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


def url_priority(url: str) -> tuple[int, int, str]:
    low = url.lower()
    meta = parse_path(url)
    # 0: Individual Written Ministerial Answer PDFs (/ans/s000... & /ans/u000...)
    if "/ans/" in low:
        return (0 if "/ans/s" in low else 1, -(meta["assembly"] or 0), url)
    # 2: Short Notice Q&A PDFs
    if "shortnotice" in low:
        return (2, -(meta["assembly"] or 0), url)
    # 3: Calling Attention & Submissions
    if meta["type"] in ("Calling Attention", "Submission"):
        return (3, -(meta["assembly"] or 0), url)
    # 4: Question Hour packets
    if meta["type"] == "Question Hour":
        return (4, -(meta["assembly"] or 0), url)
    # 5: Proceedings
    return (5, -(meta["assembly"] or 0), url)


def extract_links(html: str, page_url: str, allowed_host: str) -> tuple[list[str], list[str]]:
    soup = BeautifulSoup(html, "html.parser")
    pdfs: list[str] = []
    follow: list[str] = []

    for a in soup.find_all("a", href=True):
        href = (a.get("href") or "").strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        abs_url = urljoin(page_url, href).split("#")[0]
        parsed = urlparse(abs_url)
        if parsed.scheme not in ("http", "https"):
            continue
        if parsed.netloc.lower() != allowed_host.lower():
            continue

        path_lower = (parsed.path + "?" + parsed.query).lower()
        if parsed.path.lower().endswith(".pdf"):
            pdfs.append(abs_url)
        elif any(kw in path_lower for kw in FOLLOW_KEYWORDS) and not path_lower.endswith(
            (".jpg", ".jpeg", ".png", ".css", ".js", ".mp4")
        ):
            follow.append(abs_url)

    return pdfs, follow


def main() -> int:
    config = load_json(CONFIG_PATH, {})
    health = load_json(HEALTH_PATH, {})
    processed = set(load_json(PROCESSED_PATH, []))

    base_url = config.get("base_url", "https://www.niyamasabha.org/")
    listing_urls = list(dict.fromkeys(config.get("listing_urls", []) + config.get("session_folders", [])))
    ua = config.get("user_agent", "NavarekhaOnTheRecord/1.0 (+https://navarekha.in)")
    delay = float(config.get("delay_seconds", 1.2))

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": ua,
            "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8",
        }
    )

    checked_at = datetime.now(timezone.utc).isoformat()
    health_check = {
        "checked_at": checked_at,
        "base_url": base_url,
        "reachable": False,
        "status_code": None,
        "elapsed_ms": None,
        "final_url": None,
        "error": None,
    }

    t0 = time.monotonic()
    try:
        resp = session.get(base_url, timeout=REQUEST_TIMEOUT, allow_redirects=True)
        health_check.update(
            {
                "reachable": 200 <= resp.status_code < 400,
                "status_code": resp.status_code,
                "elapsed_ms": round((time.monotonic() - t0) * 1000),
                "final_url": resp.url,
            }
        )
    except Exception as exc:
        health_check["elapsed_ms"] = round((time.monotonic() - t0) * 1000)
        health_check["error"] = f"{type(exc).__name__}: {exc}"

    discovered_pdfs: list[str] = []
    seen_pdfs: set[str] = set()
    visited_pages: set[str] = set()
    deep_candidates: list[tuple[str, str]] = []
    listing_errors: list[dict] = []
    listing_results: list[dict] = []

    for i, lurl in enumerate(listing_urls):
        if lurl in visited_pages:
            continue
        visited_pages.add(lurl)
        if i > 0:
            time.sleep(delay)
        try:
            t_req = time.monotonic()
            r = session.get(lurl, timeout=REQUEST_TIMEOUT, allow_redirects=True)
            ms = round((time.monotonic() - t_req) * 1000)
            eff_host = urlparse(r.url).netloc or urlparse(lurl).netloc
            pdfs, follow = ([], [])
            if r.ok and "html" in (r.headers.get("Content-Type") or "").lower():
                pdfs, follow = extract_links(r.text, r.url, eff_host)
            for p in pdfs:
                if p not in seen_pdfs and not is_legislative_noise(p) and parse_path(p)["type"] != "Other":
                    seen_pdfs.add(p)
                    discovered_pdfs.append(p)
            for f in follow:
                if f not in visited_pages:
                    deep_candidates.append((f, eff_host))
            listing_results.append(
                {
                    "url": lurl,
                    "status_code": r.status_code,
                    "elapsed_ms": ms,
                    "pdfs_here": len(pdfs),
                    "follow_candidates": len(follow),
                }
            )
            print(f"[listing] {lurl} -> {r.status_code} pdfs={len(pdfs)} follow={len(follow)}")
        except Exception as exc:
            listing_errors.append({"url": lurl, "error": f"{type(exc).__name__}: {exc}"})

    # Prioritize deep-crawling qns/html/*.html answer pages first!
    deep_candidates.sort(key=lambda pair: (0 if "/qns/html/" in pair[0].lower() else 1, pair[0]))

    deep_fetched = 0
    for durl, dhost in deep_candidates:
        if deep_fetched >= MAX_DEEP_PAGES:
            break
        if durl in visited_pages:
            continue
        visited_pages.add(durl)
        deep_fetched += 1
        time.sleep(delay)
        try:
            r = session.get(durl, timeout=REQUEST_TIMEOUT, allow_redirects=True)
            if r.ok and "html" in (r.headers.get("Content-Type") or "").lower():
                eff_host = urlparse(r.url).netloc or dhost
                pdfs, _ = extract_links(r.text, r.url, eff_host)
                for p in pdfs:
                    if p not in seen_pdfs and not is_legislative_noise(p) and parse_path(p)["type"] != "Other":
                        seen_pdfs.add(p)
                        discovered_pdfs.append(p)
                print(f"[deep {deep_fetched}] {durl} -> {r.status_code} pdfs={len(pdfs)}")
        except Exception as exc:
            listing_errors.append({"url": durl, "error": f"{type(exc).__name__}: {exc}"})

    new_links = [u for u in discovered_pdfs if u not in processed]
    new_links.sort(key=url_priority)

    zero_runs = int(health.get("zero_link_runs", 0))
    zero_runs = zero_runs + 1 if len(discovered_pdfs) == 0 else 0

    alarms = health.get("alarms", {})
    alarms["site_blocked"] = not bool(health_check["reachable"])
    alarms["layout_changed"] = zero_runs >= 2

    health.update(
        {
            "last_run_at": checked_at,
            "reachability": health_check,
            "listing_results": listing_results,
            "listing_errors": listing_errors,
            "deep_pages_checked": deep_fetched,
            "links_found": len(discovered_pdfs),
            "new_links": len(new_links),
            "sample_links": new_links[:10],
            "zero_link_runs": zero_runs,
            "alarms": alarms,
        }
    )

    save_json(QUEUE_PATH, new_links)
    save_json(HEALTH_PATH, health)
    print(f"[summary] links_found={len(discovered_pdfs)} new_links={len(new_links)} zero_link_runs={zero_runs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
