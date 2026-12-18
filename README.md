# On the Record

Searchable archive of ministerial commitments from the Kerala Legislative Assembly (Question Hour, Calling Attention, and Submissions), maintained as part of [Navarekha](https://navarekha.in).

## Repository Layout
- `site/` — Static frontend served by Cloudflare Pages (`index.html` + data shards).
- `pipeline/` — Python scripts for reachability check, PDF discovery, polite downloading, and Malayalam OCR.
- `state/` — Persistent pipeline state (`processed.json`, `health.json`, `queue.json`, and per-PDF `ocr_cache/*.json`).
- `drop/` — Manual drop folder for adding PDFs by hand if the upstream site blocks automated runs.

## Status
**Phase 1 (Current):** Health check, PDF link finder, and 3-PDF Malayalam OCR quality probe via `.github/workflows/probe.yml`.
