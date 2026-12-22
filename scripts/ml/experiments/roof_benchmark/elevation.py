"""Read a bounded subset of the council DSM archive and keep only the benchmark windows."""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import requests

from ...scene_experiment import digest
from ...scene_training import atomic_json
from .cases import GSD, MANIFEST, ROOT, SIZE

ARCHIVE = "https://s3-ap-southeast-2.amazonaws.com/gis-opendata-com/2018-DSM/CoM_DSM_2018.zip"


class RangeReader(io.RawIOBase):
    """Seekable HTTP range reader for zipfile. Refuse an unbounded response or a changed archive."""

    def __init__(self, url):
        self.session = requests.Session()
        self.url = url
        with self.session.head(url, timeout=30) as response:
            response.raise_for_status()
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers["ETag"]
        self.pos = 0
        self.start = 0
        self.block = b""

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if self.pos < 0:
            raise OSError("Invalid range")
        n = min(self.size - self.pos, n if n >= 0 else self.size - self.pos)
        if n <= 0:
            return b""
        if self.start <= self.pos and self.pos + n <= self.start + len(self.block):
            start = self.pos - self.start
            self.pos += n
            return self.block[start : start + n]
        length = min(self.size - self.pos, max(65536, n))
        end = self.pos + length - 1
        with self.session.get(
            self.url,
            headers={"Range": f"bytes={self.pos}-{end}", "If-Match": self.etag},
            stream=True,
            timeout=(15, 120),
        ) as response:
            if (
                response.status_code != 206
                or response.headers.get("Content-Range") != f"bytes {self.pos}-{end}/{self.size}"
            ):
                raise OSError(f"Archive did not serve the requested range ({response.status_code})")
            self.start, self.block = self.pos, response.content
        if len(self.block) != length:
            raise OSError("Incomplete archive range")
        self.pos += n
        return self.block[:n]

    def close(self):
        self.session.close()
        super().close()


def inventory(archive):
    rows = []
    for item in archive.infolist():
        if not re.fullmatch(r"COM_[A-Z]+[0-9]+\.tfw", item.filename, re.I):
            continue
        filename = item.filename[:-4] + ".tif"
        dx, ry, rx, dy, xc, yc = map(float, archive.read(item).split())
        if abs(dx - 0.1) > 1e-5 or abs(dy + 0.1) > 1e-5 or rx or ry:
            raise ValueError("Unexpected elevation world file")
        tif = archive.getinfo(filename)
        rows.append(
            {
                "file": filename,
                "west": xc - dx / 2,
                "north": yc - dy / 2,
                "compressed": tif.compress_size,
                "crc32": tif.CRC,
            }
        )
    # Read the actual tile grid from the world files. Each selected crop is also
    # verified against the downloaded raster's own dimensions and transform.
    for row in rows:
        row["east"] = row["west"] + min(
            round(b["west"] - a["west"], 2) for a in rows for b in rows if b["west"] - a["west"] > 1
        )
        row["south"] = row["north"] - min(
            round(b["north"] - a["north"], 2)
            for a in rows
            for b in rows
            if b["north"] - a["north"] > 1
        )
    return rows


def select_tiles(tiles, cases, limit=3, budget=900_000_000):
    half = SIZE * GSD / 2
    choices = []
    for tile in tiles:
        members = [
            r
            for r in cases
            if tile["west"] + half <= r["anchor_mga55"][0] <= tile["east"] - half
            and tile["south"] + half <= r["anchor_mga55"][1] <= tile["north"] - half
        ]
        if members:
            choices.append((tile, members))
    selected = []
    covered = set()
    while len(selected) < limit:
        remaining = [(t, rs) for t, rs in choices if t["compressed"] <= budget]
        if not remaining:
            break
        item = max(
            remaining,
            key=lambda x: (len({r["use"] for r in x[1]} - covered), len(x[1]), -x[0]["compressed"]),
        )
        t, rs = item
        covered.update(r["use"] for r in rs)
        budget -= t["compressed"]
        selected.append(item)
        choices.remove(item)
    return selected


def fetch(manifest, out):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, transform_bounds
    from rasterio.windows import from_bounds

    out.mkdir(parents=True, exist_ok=True)
    catalog = out / "tiles.json"
    if catalog.exists():
        stored = json.loads(catalog.read_text())
        if stored["url"] == ARCHIVE:
            plan = select_tiles(stored["tiles"], manifest["cases"])
            cached = True
            for tile, rows in plan:
                for case in rows:
                    raster = out / (case["id"] + ".npy")
                    receipt = raster.with_suffix(".json")
                    if not (raster.is_file() and receipt.is_file()):
                        cached = False
                        break
                    record = json.loads(receipt.read_text())
                    if (
                        record["etag"] != stored["etag"]
                        or record["tile"] != tile["file"]
                        or record["crc32"] != tile["crc32"]
                        or record["anchor_mga55"] != case["anchor_mga55"]
                        or record["window_crs"] != "EPSG:28355"
                        or record["gsd_m"] != GSD
                        or digest(raster) != record["sha256"]
                    ):
                        cached = False
                        break
            if plan and cached:
                print("Verified cached elevation windows", sum(len(rows) for _, rows in plan))
                return
    with RangeReader(ARCHIVE) as remote, zipfile.ZipFile(remote) as archive:
        tiles = inventory(archive)
        plan = select_tiles(tiles, manifest["cases"])
        identity = {
            "url": ARCHIVE,
            "etag": remote.etag,
            "archive_bytes": remote.size,
            "tiles": tiles,
            "selected": [{**t, "cases": [r["id"] for r in rows]} for t, rows in plan],
        }
        atomic_json(out / "tiles.json", identity)
        print(
            "Selected DSM tiles",
            [(t["file"], len(rs), t["compressed"]) for t, rs in plan],
            flush=True,
        )
        for t, rows in plan:

            def ready(case, tile=t):
                file = out / (case["id"] + ".npy")
                receipt = out / (case["id"] + ".json")
                if not file.exists() or not receipt.exists():
                    return False
                record = json.loads(receipt.read_text())
                return (
                    record["etag"] == remote.etag
                    and record["tile"] == tile["file"]
                    and record["anchor_mga55"] == case["anchor_mga55"]
                    and record["sha256"] == digest(file)
                )

            if all(ready(case) for case in rows):
                continue
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                path = Path(tmp) / t["file"]
                with archive.open(t["file"]) as src, path.open("wb") as dest:
                    # ZipExtFile checks the member CRC when the final bytes are read.
                    shutil.copyfileobj(src, dest, length=8 * 1024**2)
                with rasterio.open(path) as ds:
                    if (
                        ds.crs is None
                        or ds.crs.to_epsg() not in (28355, 32755)
                        or abs(ds.res[0] - 0.1) > 0.001
                    ):
                        raise ValueError(
                            f"Unexpected elevation grid in {path.name}: {ds.crs} {ds.transform}"
                        )
                    for r in rows:
                        x, y = r["anchor_mga55"]
                        half = SIZE * GSD / 2
                        bounds = transform_bounds(
                            28355, ds.crs, x - half, y - half, x + half, y + half
                        )
                        window = from_bounds(*bounds, ds.transform)
                        if not (
                            0 <= window.col_off <= ds.width - window.width
                            and 0 <= window.row_off <= ds.height - window.height
                        ):
                            raise ValueError("DSM does not cover " + r["id"])
                        z = np.full((SIZE, SIZE), np.nan, np.float32)
                        reproject(
                            rasterio.band(ds, 1),
                            z,
                            src_nodata=ds.nodata,
                            dst_crs="EPSG:28355",
                            dst_transform=from_origin(x - half, y + half, GSD, GSD),
                            dst_nodata=np.nan,
                            resampling=Resampling.bilinear,
                            warp_mem_limit=64,
                        )
                        z[(z < -10) | (z > 500)] = np.nan
                        part = Path(tmp) / (r["id"] + ".npy")
                        np.save(part, z)
                        final = out / part.name
                        part.replace(final)
                        atomic_json(
                            out / (r["id"] + ".json"),
                            {
                                "case": r["id"],
                                "tile": t["file"],
                                "crc32": t["crc32"],
                                "etag": remote.etag,
                                "anchor_mga55": r["anchor_mga55"],
                                "source": ARCHIVE,
                                "units": "metres AHD",
                                "source_crs": ds.crs.to_string(),
                                "window_crs": "EPSG:28355",
                                "gsd_m": GSD,
                                "source_gsd_m": 0.1,
                                "valid_fraction": float(np.isfinite(z).mean()),
                                "sha256": digest(final),
                            },
                        )
                print("Extracted", t["file"], len(rows), "windows", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", type=Path, default=MANIFEST)
    cli.add_argument("--out", type=Path, default=ROOT / "elevation")
    args = cli.parse_args()
    fetch(json.loads(args.manifest.read_text()), args.out)
