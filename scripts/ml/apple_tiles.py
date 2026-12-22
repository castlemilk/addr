"""Apple Maps satellite tile archive (apple-tiles-v1), paced like a slow map viewer.

Downloads Apple MapKit satellite tiles (style 7, 256 px at size=1) from
`sat-cdn.apple-mapkit.com/tile` for a lon/lat box into an XYZ tree, one request
at a time, with a jittered interval and Retry-After-aware backoff. The archive
is resumable and records bytes, sha256 and response headers per tile in SQLite,
in the same layout as the Google archive (`google_tiles.py`).

Apple has no public bulk tile API: the CDN needs a short-lived `accessKey`
plus tile version `v`, scraped from the public Apple Maps web client by
`scripts/apple-session.mjs` (or supplied via APPLE_MAPS_ACCESS_KEY /
APPLE_TILE_V). Bulk extraction is outside Apple's MapKit terms, so — like the
Google mt1 archive — this is an internal review archive only: it requires
--acknowledge-terms, makes no attempt to defeat bot controls, refreshes the
session once on a 403, and stops rather than retrying around a block.

Output layout under --out:

    tiles.db                       resumable manifest (tiles + crawls tables)
    latest.json                    summary of the most recent crawl
    crawls/crawl-<UTC>.json        one summary per crawl, never rewritten
    failures.jsonl                 one row per failed tile (appended)
    README.txt                     provenance and terms
    satellite/<z>/<x>/<y>.jpg      the tiles (256 px, Web Mercator XYZ)

The accessKey is never written to disk here: latest.json, failures and logs
carry the redacted endpoint template only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sqlite3
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

import requests

from .google_tiles import iter_tiles, parse_bbox, parse_zooms, tile_ranges
from .imagery import AppleSessionCache, redact_apple_url

LAYER = "satellite"
ENDPOINT_TEMPLATE = (
    "https://sat-cdn.apple-mapkit.com/tile?style=7&size=1&scale=1"
    "&z={z}&x={x}&y={y}&v={v}&accessKey={accessKey}"
)
ENDPOINT_REDACTED = (
    "https://sat-cdn.apple-mapkit.com/tile?style=7&size=1&scale=1"
    "&z={z}&x={x}&y={y}&v={v}&accessKey=***"
)
ATTRIBUTION = "Imagery © Apple (Apple Maps satellite, style 7; capture date not exposed by the tile service)."
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Safari/605.1.15"
DEFAULT_BBOX = (145.298, -37.803, 145.354, -37.758)  # W,S,E,N: Mooroolbark scan
DEFAULT_ZOOMS = (18, 19, 20)
DEFAULT_INTERVAL = 0.5  # one request every 0.5 s, jittered: ~5 h for the full scan
JPEG_MAGIC = b"\xff\xd8\xff"

SCHEMA = """
CREATE TABLE IF NOT EXISTS tiles (
    z INTEGER NOT NULL,
    x INTEGER NOT NULL,
    y INTEGER NOT NULL,
    path TEXT NOT NULL,
    bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    last_modified TEXT,
    etag TEXT,
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (z, x, y)
);
CREATE TABLE IF NOT EXISTS crawls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    bbox TEXT NOT NULL,
    zooms TEXT NOT NULL,
    expected INTEGER NOT NULL,
    fetched INTEGER NOT NULL DEFAULT 0,
    adopted INTEGER NOT NULL DEFAULT 0,
    skipped INTEGER NOT NULL DEFAULT 0,
    failed INTEGER NOT NULL DEFAULT 0,
    bytes INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    detail TEXT
);
"""


class FetchError(Exception):
    def __init__(self, status: int | None, message: str, *, retryable: bool, retry_after: float = 0.0):
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after


class Tile:
    __slots__ = ("z", "x", "y")

    def __init__(self, z: int, x: int, y: int):
        self.z, self.x, self.y = z, x, y

    @property
    def relpath(self) -> Path:
        return Path(LAYER) / str(self.z) / str(self.x) / f"{self.y}.jpg"


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def tile_url(tile: Tile, session) -> str:
    return ENDPOINT_TEMPLATE.format(
        z=tile.z, x=tile.x, y=tile.y,
        v=quote(session.tile_v, safe=""),
        accessKey=quote(session.access_key, safe=""),
    )


class Archive:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(root / "tiles.db", timeout=30)
        self.conn.execute("PRAGMA busy_timeout=30000")
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self):
        self.conn.close()

    def tile_path(self, tile: Tile) -> Path:
        return self.root / tile.relpath

    def load_index(self) -> dict[tuple[int, int, int], sqlite3.Row]:
        return {(r["z"], r["x"], r["y"]): r for r in self.conn.execute("SELECT * FROM tiles")}

    def adopt(self, tile: Tile):
        path = self.tile_path(tile)
        try:
            if path.stat().st_size == 0:
                return None
            with path.open("rb") as handle:
                if handle.read(3) != JPEG_MAGIC:
                    return None
        except OSError:
            return None
        row = {
            "z": tile.z, "x": tile.x, "y": tile.y,
            "path": str(tile.relpath), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "last_modified": None, "etag": None, "fetched_at": now(),
        }
        self.record(row)
        return row

    def record(self, row: dict):
        self.conn.execute(
            "INSERT OR REPLACE INTO tiles (z,x,y,path,bytes,sha256,last_modified,etag,fetched_at)"
            " VALUES (:z,:x,:y,:path,:bytes,:sha256,:last_modified,:etag,:fetched_at)",
            row,
        )

    def start_crawl(self, bbox, zooms, expected) -> int:
        cur = self.conn.execute(
            "INSERT INTO crawls (started_at,bbox,zooms,expected,status) VALUES (?,?,?,?,?)",
            (now(), json.dumps(bbox), json.dumps(zooms), expected, "running"),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def finish_crawl(self, crawl_id: int, **fields):
        self.conn.execute(
            "UPDATE crawls SET finished_at=?, fetched=?, adopted=?, skipped=?, failed=?,"
            " bytes=?, status=?, detail=? WHERE id=?",
            (now(), fields["fetched"], fields["adopted"], fields["skipped"], fields["failed"],
             fields["bytes"], fields["status"], fields.get("detail"), crawl_id),
        )
        self.conn.commit()

    def summary(self, crawl_id: int, bbox, zooms, *, tile_v: str | None = None) -> dict:
        crawl = self.conn.execute("SELECT * FROM crawls WHERE id=?", (crawl_id,)).fetchone()
        per_zoom = []
        for z, xmin, xmax, ymin, ymax in tile_ranges(bbox, zooms):
            rows = self.conn.execute(
                "SELECT bytes,last_modified FROM tiles WHERE z=? AND x BETWEEN ? AND ? AND y BETWEEN ? AND ?",
                (z, xmin, xmax, ymin, ymax),
            ).fetchall()
            dates = Counter(r["last_modified"] or "unknown" for r in rows)
            per_zoom.append({
                "z": z, "tiles": len(rows), "bytes": sum(r["bytes"] for r in rows),
                "last_modified": dict(sorted(dates.items())),
                "known_capture_date": None,
            })
        return {
            "format": "apple-tiles-v1",
            "provider": "Apple Maps satellite (sat-cdn.apple-mapkit.com, style 7)",
            "layer": LAYER,
            "attribution": ATTRIBUTION,
            "endpoint_template": ENDPOINT_REDACTED,
            "tile_version": tile_v,
            "capture_date": "unknown: the tile service exposes no capture date "
                            "(ETag/Cache-Control only; max-age 2592000 at fetch time)",
            "bbox_wsen": list(bbox),
            "zooms": list(zooms),
            "crawl": dict(crawl) if crawl else None,
            "archive": {
                "tiles": sum(z["tiles"] for z in per_zoom),
                "bytes": sum(z["bytes"] for z in per_zoom),
                "per_zoom": per_zoom,
            },
        }

    def write_summary(self, summary: dict) -> Path:
        (self.root / "crawls").mkdir(exist_ok=True)
        started = summary["crawl"]["started_at"].replace(":", "").replace("-", "")
        dated = self.root / "crawls" / f"crawl-{started}.json"
        text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
        dated.write_text(text)
        (self.root / "latest.json").write_text(text)
        return dated


def fetch_tile(http_session, tile: Tile, root: Path, timeout: float, apple_sessions: AppleSessionCache) -> dict:
    session = apple_sessions.get()
    url = tile_url(tile, session)
    try:
        response = http_session.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    except requests.RequestException as exc:
        raise FetchError(None, f"request failed: {exc}", retryable=True) from exc
    if response.status_code != 200:
        retry_after = 0.0
        try:
            retry_after = float(response.headers.get("Retry-After", "0") or 0)
        except ValueError:
            pass
        retryable = response.status_code in (429, 500, 502, 503, 504)
        raise FetchError(response.status_code,
                         f"HTTP {response.status_code}: {response.text[:120].strip()}",
                         retryable=retryable, retry_after=retry_after)
    body = response.content
    if not body.startswith(JPEG_MAGIC):
        raise FetchError(response.status_code,
                         f"not a JPEG ({response.headers.get('Content-Type')}, {len(body)} bytes)",
                         retryable=False)
    path = root / tile.relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{tile.y}.{os.getpid()}.part")
    part.write_bytes(body)
    os.replace(part, path)
    return {
        "z": tile.z, "x": tile.x, "y": tile.y, "path": str(tile.relpath),
        "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(),
        "last_modified": response.headers.get("Last-Modified"),
        "etag": response.headers.get("ETag"), "fetched_at": now(),
    }


def download_with_retries(http_session, tile, root, timeout, retries, apple_sessions: AppleSessionCache):
    last = None
    refreshed = False
    attempt = 0
    while attempt <= retries:
        try:
            return fetch_tile(http_session, tile, root, timeout, apple_sessions)
        except FetchError as exc:
            last = exc
            # An expired accessKey is a 403: refresh the shared session once
            # and retry; a second 403 is a block, which stops the crawl.
            if exc.status == 403 and not refreshed:
                refreshed = True
                apple_sessions.get(force=True)
                continue
            if not exc.retryable or attempt == retries:
                raise
            wait = max(exc.retry_after, min(5 * 2**attempt, 60))
            if exc.status is None:
                wait = max(wait, 15)  # DNS / connection outage: give the resolver time
            print(f"  retry z{tile.z}/{tile.x}/{tile.y} in {wait:.0f}s: {exc}", file=sys.stderr, flush=True)
            time.sleep(wait)
            attempt += 1
    assert last is not None
    raise last


def write_readme(root: Path):
    (root / "README.txt").write_text(
        "Apple Maps satellite tile archive\n"
        "=================================\n\n"
        f"Layer: {LAYER} (sat-cdn.apple-mapkit.com/tile, style 7, size=1, JPEG, Web Mercator)\n"
        f"Attribution: {ATTRIBUTION}\n\n"
        "This is an internal review archive fetched with a short-lived MapKit accessKey\n"
        "scraped from the public Apple Maps web client (scripts/apple-session.mjs). Apple\n"
        "offers no bulk tile licence for this endpoint; bulk extraction is outside the\n"
        "MapKit terms. The crawl is single-threaded, paced, refreshes the session on a\n"
        "403, and stops on a repeated authorisation/block failure.\n\n"
        "The tile service exposes no capture date. Judge currency from the imagery\n"
        "itself, never from the crawl or fetch dates recorded in tiles.db.\n\n"
        "tiles.db records sha256, bytes, ETag and Last-Modified for every tile;\n"
        "latest.json summarises the most recent crawl. The accessKey is never stored.\n"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bbox", type=parse_bbox, default=DEFAULT_BBOX)
    parser.add_argument("--zooms", type=parse_zooms, default=DEFAULT_ZOOMS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL,
                        help="seconds between requests before jitter (default: 0.5)")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-consecutive-failures", type=int, default=30,
                        help="abort after this many failures without a success (default: 30)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--acknowledge-terms", action="store_true",
                        help="required: record that this internal archive uses a scraped MapKit "
                             "session outside Apple's bulk-extraction terms")
    args = parser.parse_args(argv)

    bbox, zooms = tuple(args.bbox), tuple(args.zooms)
    ranges = tile_ranges(bbox, zooms)
    counts = {z: (xmax - xmin + 1) * (ymax - ymin + 1) for z, xmin, xmax, ymin, ymax in ranges}
    expected = sum(counts.values())
    print(f"plan: {expected:,} tiles for bbox {bbox} zooms {zooms} -> {args.out}")
    for z, xmin, xmax, ymin, ymax in ranges:
        print(f"  z{z}: {counts[z]:,} tiles  x {xmin}-{xmax}  y {ymin}-{ymax}")
    print(f"pace: one request every {args.interval:.2f}s (jittered), single worker")
    if args.dry_run:
        return 0

    archive = Archive(args.out)
    write_readme(args.out)

    if args.verify:
        index = archive.load_index()
        missing = broken = 0
        for tile in iter_tiles(bbox, zooms):
            row = index.get((tile.z, tile.x, tile.y))
            path = archive.tile_path(tile)
            if row is None:
                missing += 1
            elif not path.exists() or path.stat().st_size != row["bytes"]:
                broken += 1
        total = archive.conn.execute("SELECT COUNT(*),COALESCE(SUM(bytes),0) FROM tiles").fetchone()
        print(f"verify: {total[0]:,} manifest rows, {total[1]:,} bytes; "
              f"{missing:,} planned tiles missing, {broken:,} manifest/file mismatches")
        archive.close()
        return 0 if missing == 0 and broken == 0 else 1

    if not args.acknowledge_terms:
        print(
            "refusing to crawl without --acknowledge-terms.\n"
            "The sat-cdn tile endpoint needs a MapKit accessKey scraped from the public\n"
            "Apple Maps web client; bulk extraction is outside Apple's MapKit terms.\n"
            "Use this only as an internal review archive. Set APPLE_MAPS_ACCESS_KEY and\n"
            "APPLE_TILE_V to reuse an existing session instead of scraping a new one.",
            file=sys.stderr,
        )
        archive.close()
        return 2

    crawl_id = archive.start_crawl(bbox, zooms, expected)
    fetched = adopted = skipped = failed = 0
    consecutive_failures = 0
    status = "complete"
    detail = None

    index = archive.load_index()
    todo: list[Tile] = []
    for gt_tile in iter_tiles(bbox, zooms):
        tile = Tile(gt_tile.z, gt_tile.x, gt_tile.y)
        row = index.get((tile.z, tile.x, tile.y))
        path = archive.tile_path(tile)
        if row is not None and path.exists() and not args.force:
            skipped += 1
            continue
        if row is None and path.exists() and not args.force:
            if archive.adopt(tile) is not None:
                adopted += 1
                continue
        todo.append(tile)
    if args.limit:
        todo = todo[: args.limit]

    print(f"resume: {skipped:,} archived, {adopted:,} adopted, {len(todo):,} to fetch")
    apple_sessions = AppleSessionCache()
    http_session = requests.Session()
    started = time.monotonic()
    failure_rows: list[dict] = []
    try:
        for done, tile in enumerate(todo, 1):
            try:
                row = download_with_retries(http_session, tile, args.out, args.timeout, args.retries, apple_sessions)
            except FetchError as exc:
                failed += 1
                consecutive_failures += 1
                failure_rows.append({"z": tile.z, "x": tile.x, "y": tile.y,
                                     "status": exc.status, "error": str(exc), "at": now()})
                if exc.status in (401, 403):
                    status, detail = "aborted", f"authorisation/block failure: {exc}"
                    break
                if consecutive_failures >= args.max_consecutive_failures:
                    status, detail = "aborted", f"{consecutive_failures} consecutive failures; last: {exc}"
                    break
                time.sleep(5)
            else:
                consecutive_failures = 0
                fetched += 1
                archive.record(row)
                if done % 100 == 0:
                    archive.conn.commit()
            if done % 100 == 0 or done == len(todo):
                elapsed = max(time.monotonic() - started, 1e-9)
                rate = done / elapsed
                remaining = (len(todo) - done) / rate if rate else 0
                print(f"  {done:,}/{len(todo):,} fetched={fetched:,} failed={failed:,} "
                      f"{rate:.2f} tiles/s eta {remaining/3600:.1f} h", flush=True)
            time.sleep(max(0.0, args.interval * random.uniform(0.8, 1.2)))
    except KeyboardInterrupt:
        status, detail = "interrupted", "KeyboardInterrupt"
        print("\ninterrupted; manifest keeps every completed tile", file=sys.stderr)
    finally:
        http_session.close()
        archive.conn.commit()

    if failure_rows:
        with (args.out / "failures.jsonl").open("a") as handle:
            for row in failure_rows:
                handle.write(json.dumps(row) + "\n")

    total_bytes = archive.conn.execute("SELECT COALESCE(SUM(bytes),0) FROM tiles").fetchone()[0]
    archive.finish_crawl(crawl_id, fetched=fetched, adopted=adopted, skipped=skipped,
                         failed=failed, bytes=total_bytes, status=status, detail=detail)
    tile_v = None
    try:
        tile_v = apple_sessions.get().tile_v
    except Exception:  # a crawl that never fetched (e.g. immediate abort) may have no session
        tile_v = None
    summary = archive.summary(crawl_id, bbox, zooms, tile_v=tile_v)
    summary["run"] = {
        "fetched": fetched, "adopted": adopted, "skipped": skipped, "failed": failed,
        "duration_s": round(time.monotonic() - started, 1),
        "interval_s": args.interval,
        "session_refreshes": apple_sessions.refresh_count,
        "endpoint_template": redact_apple_url(ENDPOINT_TEMPLATE),
        "failures_file": "failures.jsonl" if failure_rows else None,
    }
    path = archive.write_summary(summary)
    print(f"{status}: {fetched:,} fetched, {adopted:,} adopted, {skipped:,} skipped, {failed:,} failed; "
          f"{total_bytes:,} bytes total; summary {path}")
    archive.close()
    return 0 if status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
