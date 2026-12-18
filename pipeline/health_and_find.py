"""Step 1 (Phase 1): Check Assembly site reachability and discover PDF links."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "pipeline" / "config.json"
STATE_DIR = ROOT / "state"
HEALTH_PATH = STATE_DIR / "health.json"
PROCESSED_PATH = STATE_DIR / "processed.json"
QUEUE_PATH = STATE_DIR / "queue.json"

FOLLOW_KEYWORDS = ("kla", "session", "proceedings", "question", "calling", "submission")
MAX_DEEP_PAGES = 40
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
        if parsed.path.lower().endswith(".pdf") or ".pdf" in path_lower:
            pdfs.append(abs_url)
        elif any(kw in path_lower for kw in FOLLOW_KEYWORDS):
            follow.append(abs_url)

    return pdfs, follow


def main() -> int:
    config = load_json(CONFIG_PATH, {})
    health = load_json(HEALTH_PATH, {})
    processed = set(load_json(PROCESSED_PATH, []))

    base_url = config.get("base_url", "https://www.niyamasabha.nic.in/")
    listing_urls = list(dict.fromkeys(config.get("listing_urls", []) + config.get("session_folders", [])))
    ua = config.get("user_agent", "NavarekhaOnTheRecord/0.1 (+https://navarekha.in)")
    delay = float(config.get("delay_seconds", 5))

    headers = {"User-Agent": ua, "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8"}
    session = requests.Session()
    session.headers.update(headers)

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
        elapsed_ms = round((time.monotonic() - t0) * 1000)
        health_check.update(
            {
                "reachable": 200 <= resp.status_code < 400,
                "status_code": resp.status_code,
                "elapsed_ms": elapsed_ms,
                "final_url": resp.url,
            }
        )
    except Exception as exc:
        elapsed_ms = round((time.monotonic() - t0) * 1000)
        health_check["elapsed_ms"] = elapsed_ms
        health_check["error"] = f"{type(exc).__name__}: {exc}"

    print(
        f"[health] {base_url} -> reachable={health_check['reachable']} "
        f"status={health_check['status_code']} elapsed={health_check['elapsed_ms']}ms "
        f"err={health_check['error']}"
    )

    discovered_pdfs: list[str] = []
    seen_pdfs: set[str] = set()
    visited_pages: set[str] = set()
    deep_candidates: list[tuple[str, str]] = []
    listing_errors: list[dict] = []
    listing_results: list[dict] = []

    for lurl in listing_urls:
        if lurl in visited_pages:
            continue
        visited_pages.add(lurl)
        host = urlparse(lurl).netloc
        time.sleep(delay if len(visited_pages) > 1 else 0)
        try:
            t_req = time.monotonic()
            r = session.get(lurl, timeout=REQUEST_TIMEOUT, allow_redirects=True)
            ms = round((time.monotonic() - t_req) * 1000)
            eff_host = urlparse(r.url).netloc or host
            pdfs, follow = ([], [])
            if r.ok and "html" in (r.headers.get("Content-Type") or "").lower():
                pdfs, follow = extract_links(r.text, r.url, eff_host)
            for p in pdfs:
                if p not in seen_pdfs:
                    seen_pdfs.add(p)
                    discovered_pdfs.append(p)
            for f in follow:
                if f not in visited_pages:
                    deep_candidates.append((f, eff_host))
            listing_results.append(
                {
                    "url": lurl,
                    "final_url": r.url,
                    "status_code": r.status_code,
                    "elapsed_ms": ms,
                    "pdfs_here": len(pdfs),
                    "follow_candidates": len(follow),
                }
            )
            print(f"[listing] {lurl} -> status={r.status_code} ({ms}ms) pdfs={len(pdfs)} follow={len(follow)}")
        except Exception as exc:
            listing_errors.append({"url": lurl, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[listing] {lurl} -> ERROR: {type(exc).__name__}: {exc}")

    # Follow one level deep up to MAX_DEEP_PAGES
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
                    if p not in seen_pdfs:
                        seen_pdfs.add(p)
                        discovered_pdfs.append(p)
                print(f"[deep {deep_fetched}] {durl} -> status={r.status_code} pdfs={len(pdfs)}")
        except Exception as exc:
            listing_errors.append({"url": durl, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[deep {deep_fetched}] {durl} -> ERROR: {type(exc).__name__}: {exc}")

    new_links = [u for u in discovered_pdfs if u not in processed]
    zero_runs = int(health.get("zero_link_runs", 0))
    zero_runs = zero_runs + 1 if len(discovered_pdfs) == 0 else 0

    health.update(
        {
            "last_run_at": checked_at,
            "reachability": health_check,
            "listing_results": listing_results,
            "listing_errors": listing_errors,
            "deep_pages_checked": deep_fetched,
            "links_found": len(discovered_pdfs),
            "new_links": len(new_links),
            "sample_links": discovered_pdfs[:10],
            "zero_link_runs": zero_runs,
        }
    )

    save_json(QUEUE_PATH, new_links)
    save_json(HEALTH_PATH, health)
    print(f"[summary] links_found={len(discovered_pdfs)} new_links={len(new_links)} zero_link_runs={zero_runs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
