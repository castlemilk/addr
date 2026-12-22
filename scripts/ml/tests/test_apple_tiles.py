import hashlib
import io

import pytest
import requests
from PIL import Image
from scripts.ml import apple_tiles as at
from scripts.ml.imagery import (
    AppleSession,
    AppleSessionCache,
    ImageryFetcher,
    fetch_apple_session,
    redact_apple_url,
)

JPEG = b"\xff\xd8\xff\xe0" + b"0" * 64


def jpeg_bytes(size=16):
    buffer = io.BytesIO()
    Image.new("RGB", (size, size), (80, 90, 70)).save(buffer, format="JPEG")
    return buffer.getvalue()


class FakeResponse:
    def __init__(self, body=JPEG, status=200, headers=None):
        self.content = body
        self.status_code = status
        self.headers = headers or {}
        self.text = body.decode("utf-8", "replace") if isinstance(body, (bytes, bytearray)) else str(body)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)


class SequenceSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.urls = []
        self.headers = {}

    def get(self, url, **kwargs):
        self.urls.append(url)
        return self.responses.pop(0)


def sequence_cache(sessions):
    """An AppleSessionCache whose fetcher hands out `sessions` in order."""
    remaining = list(sessions)
    return AppleSessionCache(fetcher=lambda: remaining.pop(0))


def test_mooroolbark_plan_matches_the_google_grid():
    ranges = at.tile_ranges(at.DEFAULT_BBOX, at.DEFAULT_ZOOMS)
    counts = [(xmax - xmin + 1) * (ymax - ymin + 1) for _, xmin, xmax, ymin, ymax in ranges]
    assert counts == [1764, 6972, 27224]


def test_tile_url_quotes_the_access_key_and_redacts_for_logs():
    session = AppleSession(access_key="a+b/c=", tile_v="10491")
    url = at.tile_url(at.Tile(19, 473770, 321668), session)
    assert "accessKey=a%2Bb%2Fc%3D" in url and "v=10491" in url and "style=7" in url
    assert "a+b/c=" not in redact_apple_url(url)


def test_fetch_tile_writes_jpeg_and_keeps_headers(tmp_path):
    cache = sequence_cache([AppleSession("key-1", "10491")])
    session = SequenceSession([FakeResponse(headers={"ETag": '"abc"'})])
    tile = at.Tile(20, 947539, 643305)
    row = at.fetch_tile(session, tile, tmp_path, timeout=5, apple_sessions=cache)
    assert (tmp_path / tile.relpath).read_bytes() == JPEG
    assert row["bytes"] == len(JPEG) and row["sha256"] == hashlib.sha256(JPEG).hexdigest()
    assert row["etag"] == '"abc"'
    assert "accessKey=key-1" in session.urls[0]
    assert not list(tmp_path.rglob("*.part"))


def test_fetch_tile_rejects_html(tmp_path):
    cache = sequence_cache([AppleSession("key-1", "10491")])
    session = SequenceSession([FakeResponse(body=b"<html>sorry</html>", headers={"Content-Type": "text/html"})])
    with pytest.raises(at.FetchError) as error:
        at.fetch_tile(session, at.Tile(18, 1, 1), tmp_path, timeout=5, apple_sessions=cache)
    assert "not a JPEG" in str(error.value) and not error.value.retryable


def test_expired_key_refreshes_once_then_succeeds(tmp_path):
    sessions = [AppleSession("old-key", "10491"), AppleSession("new-key", "10492")]
    cache = sequence_cache(sessions)
    session = SequenceSession([FakeResponse(body=b"Forbidden", status=403), FakeResponse()])
    row = at.download_with_retries(session, at.Tile(18, 1, 1), tmp_path, timeout=5, retries=1,
                                   apple_sessions=cache)
    assert row["bytes"] == len(JPEG)
    assert "accessKey=old-key" in session.urls[0] and "accessKey=new-key" in session.urls[1]
    assert cache.refresh_count == 2


def test_second_403_is_a_block_not_a_retry_loop(tmp_path):
    cache = sequence_cache([AppleSession("old-key", "10491"), AppleSession("new-key", "10492")])
    session = SequenceSession([FakeResponse(body=b"Forbidden", status=403),
                               FakeResponse(body=b"Forbidden", status=403)])
    with pytest.raises(at.FetchError) as error:
        at.download_with_retries(session, at.Tile(18, 1, 1), tmp_path, timeout=5, retries=3,
                                 apple_sessions=cache)
    assert error.value.status == 403 and len(session.urls) == 2


def test_terms_gate_makes_no_requests(tmp_path):
    assert at.main(["--out", str(tmp_path), "--limit", "1"]) == 2
    assert not list(tmp_path.rglob("*.jpg"))


def test_summary_records_no_capture_date_and_no_key(tmp_path):
    archive = at.Archive(tmp_path)
    crawl = archive.start_crawl(at.DEFAULT_BBOX, (20,), 1)
    tile = at.Tile(20, 947539, 643305)
    archive.record({
        "z": 20, "x": 947539, "y": 643305, "path": tile.relpath.as_posix(),
        "bytes": 120, "sha256": "a" * 64, "last_modified": None, "etag": '"e"', "fetched_at": at.now(),
    })
    archive.finish_crawl(crawl, fetched=1, adopted=0, skipped=0, failed=0, bytes=120, status="complete")
    summary = archive.summary(crawl, at.DEFAULT_BBOX, (20,), tile_v="10491")
    assert summary["archive"]["tiles"] == 1
    assert summary["archive"]["per_zoom"][0]["known_capture_date"] is None
    assert "unknown" in summary["capture_date"]
    assert summary["tile_version"] == "10491"
    assert "accessKey=***" in summary["endpoint_template"]
    archive.close()


def test_session_cache_ttl_and_force():
    clock = {"now": 1000.0}
    issued = []

    def fetcher():
        issued.append(len(issued) + 1)
        return AppleSession(f"key-{issued[-1]}", "10491")

    cache = AppleSessionCache(ttl_s=60, fetcher=fetcher, clock=lambda: clock["now"])
    assert cache.get().access_key == "key-1"
    assert cache.get().access_key == "key-1"  # still fresh
    clock["now"] += 61
    assert cache.get().access_key == "key-2"  # TTL expiry
    assert cache.get(force=True).access_key == "key-3"
    assert cache.refresh_count == 3


def test_fetch_apple_session_env_override_and_partial_env():
    env = {"APPLE_MAPS_ACCESS_KEY": "env-key", "APPLE_TILE_V": "777"}
    session = fetch_apple_session(env=env)
    assert session.access_key == "env-key" and session.tile_v == "777"
    with pytest.raises(RuntimeError, match="must be set together"):
        fetch_apple_session(env={"APPLE_MAPS_ACCESS_KEY": "env-key"})


def test_fetch_apple_session_parses_helper_stdout():
    class Result:
        returncode = 0
        stdout = '{"accessKey": "helper-key", "v": "10491", "style": "7"}\n'
        stderr = ""

    session = fetch_apple_session(env={}, runner=lambda *a, **k: Result())
    assert session.access_key == "helper-key" and session.tile_v == "10491"


def test_fetcher_tile_url_uses_session_and_quoting(tmp_path):
    cache = sequence_cache([AppleSession("x+y/z=", "10491")])
    fetcher = ImageryFetcher(provider="apple", cache_dir=tmp_path, apple_sessions=cache)
    url = fetcher._tile_url(20, 947541, 643336)
    assert "sat-cdn.apple-mapkit.com/tile?style=7" in url
    assert "accessKey=x%2By%2Fz%3D" in url and "v=10491" in url


def test_fetcher_refreshes_session_on_403(tmp_path):
    cache = sequence_cache([AppleSession("stale", "10491"), AppleSession("fresh", "10492")])
    session = SequenceSession([FakeResponse(status=403), FakeResponse(body=jpeg_bytes())])
    fetcher = ImageryFetcher(provider="apple", cache_dir=tmp_path, session=session,
                             apple_sessions=cache, retries=1)
    image = fetcher._child(19, 473770, 321668)
    assert image is not None and image.size == (16, 16)
    assert "accessKey=stale" in session.urls[0] and "accessKey=fresh" in session.urls[1]


def test_imagery_sources_registers_apple_and_redacts_manifest(tmp_path):
    from scripts.ml import imagery_sources as isrc

    provider = isrc.PROVIDERS["apple"]
    assert provider.fetchable and provider.served_max_zoom == 22 and provider.recommended_zoom == 21
    assert "accessKey={secret}" in provider.template

    cache = isrc.TileCache("apple", root=tmp_path, retries=1)
    cache._apple_sessions = sequence_cache([AppleSession("stale-key", "10491"),
                                            AppleSession("fresh-key", "10492")])
    cache.session = SequenceSession([FakeResponse(body=b"Forbidden", status=403),
                                     FakeResponse(body=jpeg_bytes(256))])
    image = cache.tile(20, 947541, 643336)
    assert image is not None and image.shape == (256, 256, 3)
    record = cache.record(20, 947541, 643336)
    assert "${APPLE_MAPS_ACCESS_KEY}" in record["url"] and "v=10492" in record["url"]
    assert "stale-key" not in record["url"] and "fresh-key" not in record["url"]
    cache.save()


def test_imagery_sources_adopted_apple_tile_records_redacted_placeholder_v(tmp_path):
    """Offline adoption must not scrape a session or record v=None."""
    from scripts.ml import imagery_sources as isrc

    cache = isrc.TileCache("apple", root=tmp_path, offline=True)
    path = cache.tile_path(20, 947541, 643336)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(jpeg_bytes(256))
    image = cache.tile(20, 947541, 643336)
    assert image is not None and image.shape == (256, 256, 3)
    record = cache.record(20, 947541, 643336)
    assert record["source"].startswith("adopted")
    assert "v=${APPLE_TILE_V}" in record["url"] and "v=None" not in record["url"]
    assert "${APPLE_MAPS_ACCESS_KEY}" in record["url"]
