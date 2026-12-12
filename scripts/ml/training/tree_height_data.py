"""Frozen weak tree-height examples using only the open Vicmap Tree Urban survey."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..scene_split import group_split
from ..tiles import WORLD_SPAN_M, lonlat_to_tile_xy

SOURCE = Path("data/vicmap/tree-urban-mooroolbark.sqlite")
SPLITS = ("train", "validation", "test", "transfer", "east")
INNER_M, OUTER_M = 8, 24
# The entire footprint of the earlier map experiment, including the camera
# positions inspected during development. Reserve every intersecting z17 cell.
PRIOR_AREA = (145.3008, -37.7982, 145.3282, -37.7718)
# The pilot looked at matched footprints only in PRIOR_AREA. Refit without
# the entire eastern district before checking transfer to those outlines.
EAST_COLUMN = 118449
META = {
    "source": "https://discover.data.vic.gov.au/dataset/vicmap-vegetation-tree-urban-point",
    "licence": "https://creativecommons.org/licenses/by/4.0/",
    "sourceId": "ANZVI0008103701",
    "sourceDates": ["2019-10-23", "2019-11-05"],
    "heightId": "ANZVI0008103503",
    "heightDates": ["2017-11-28", "2018-10-27"],
}


def sha(path: Path) -> str:
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def encode(value) -> bytes:
    return (
        json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def source_rows(path: Path):
    """The read-only map index keeps ineligible points with null radius and height."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA user_version").fetchone()[0] != 1:
            raise ValueError("Unsupported tree index")
        (record,) = db.execute("SELECT details FROM provenance").fetchall()
        provenance = json.loads(record[0])
        if any(provenance.get(k) != v for k, v in META.items()) or not provenance.get(
            "attribution"
        ):
            raise ValueError("Missing or incompatible survey metadata. Run task map:tree-heights.")
        pages = provenance.get("pages", [])
        if (
            not pages
            or len({p["url"] for p in pages}) != len(pages)
            or any(
                not re.fullmatch("[0-9a-f]{64}", p["sha256"])
                or not p["url"].startswith("https://opendata.maps.vic.gov.au/geoserver/wfs?")
                or not isinstance(p["count"], int)
                or p["count"] < 0
                for p in pages
            )
        ):
            raise ValueError("Missing source hashes or unrecognised survey")
        rows = db.execute(
            "SELECT ufi, lon, lat, radius, height, x_m, y_m FROM tree ORDER BY ufi"
        ).fetchall()
        if not rows or len(rows) > sum(p["count"] for p in pages):
            raise ValueError("Invalid source counts")
        if len({row[0] for row in rows}) != len(rows) or any(
            not re.fullmatch("[0-9a-f]{32}", r[0]) for r in rows
        ):
            raise ValueError("Invalid or duplicate Vicmap tree identifier")
    return provenance, rows


def role(x: int, y: int) -> str:
    if x >= EAST_COLUMN:
        return "east"
    west, south, east, north = PRIOR_AREA
    left, top = lonlat_to_tile_xy(west, north, 17)
    right, bottom = lonlat_to_tile_xy(east, south, 17)
    if x < right and x + 1 > left and y < bottom and y + 1 > top:
        return "transfer"
    return group_split(f"z17:{x}:{y}")


def neighbourhood(xy, radii, scale):
    """Neighbour sizes only. No height field, species, address, imagery or location feature.

    Use distances in ground metres at each centre, matching Studio registration.
    The inner exclusion also keeps a slightly misregistered self out of context.
    """
    tree = cKDTree(xy)
    ids = tree.query_ball_point(xy, OUTER_M / scale, return_sorted=True)
    owner = np.repeat(np.arange(len(xy)), [len(row) for row in ids])
    neighbours = np.concatenate(ids)
    delta = xy[neighbours] - xy[owner]
    mask = np.sum(delta**2, axis=1) * scale[owner] ** 2 >= INNER_M**2
    counts = np.bincount(owner[mask], minlength=len(ids))
    sums = np.bincount(owner[mask], weights=radii[neighbours[mask]] ** 2, minlength=len(ids))
    return counts, sums


def examples(rows, bounds):
    """Reserve a guard band around each cell and each edge of the download."""
    rejects = Counter()
    locations = Counter((x, y) for _, x, y, *_ in rows)
    west, south, east, north = bounds
    start = lonlat_to_tile_xy(west, north, 17)
    end = lonlat_to_tile_xy(east, south, 17)
    keep = []
    for uid, x, y, radius, height, rx, ry in rows:
        if not all(math.isfinite(v) for v in (x, y)) or not (
            west - 0.0001 <= x <= east + 0.0001 and south - 0.0001 <= y <= north + 0.0001
        ):
            raise ValueError("Tree outside the imported grid")
        if locations[x, y] != 1:
            rejects["shared_location"] += 1
        elif radius is None:
            rejects["dense_or_incompatible"] += 1
        elif (
            not all(v is not None and math.isfinite(v) and 0 < v <= 25 for v in (radius, rx, ry))
            or abs((rx + ry) / 2 - radius) > 0.011
        ):
            rejects["unusable_size"] += 1
        else:
            keep.append((uid, x, y, radius, height))
    if not keep:
        raise ValueError("No usable crowns")
    xy = np.asarray([lonlat_to_tile_xy(x, y, 17) for _, x, y, *_ in keep])
    scale = np.cos(np.radians([y for _, _, y, *_ in keep])) * (WORLD_SPAN_M / 2**17)
    radii = np.asarray([r for _, _, _, r, _ in keep])
    counts, sums = neighbourhood(xy, radii, scale)
    by_group = defaultdict(list)
    for i, (uid, _, _, r, height) in enumerate(keep):
        if height is None or not 1.5 <= height <= 45:
            rejects["unusable_height"] += 1
            continue
        a, b = xy[i]
        x, y = math.floor(a), math.floor(b)
        clearance = min(
            a - x, x + 1 - a, b - y, y + 1 - b, a - start[0], b - start[1], end[0] - a, end[1] - b
        )
        if clearance * scale[i] <= OUTER_M + 2:
            rejects["geographic_buffer"] += 1
            continue
        by_group[x, y].append(
            {
                "ufi": uid,
                "cell": f"z17:{x}:{y}",
                "radius": r,
                "height": height,
                "neighbours": int(counts[i]),
                "sum_r2": round(float(sums[i]), 6),
            }
        )
    parts = {key: [] for key in SPLITS}
    for cell, objects in sorted(by_group.items()):
        parts[role(*cell)].extend(objects)
    return parts, dict(rejects)


def export_corpus(source: Path, directory: Path) -> dict:
    fingerprint = sha(source)
    provenance, rows = source_rows(source)
    if sha(source) != fingerprint:
        raise ValueError("Source changed during extraction")
    parts, withheld = examples(rows, provenance["bounds"])
    if sum(map(len, parts.values())) + sum(withheld.values()) != len(rows):
        raise ValueError("Unaccounted source records")
    splits = {}
    for key, batch in parts.items():
        cells = sorted({r["cell"] for r in batch})
        if len(cells) < 10 or len(batch) < (3000 if key == "train" else 500):
            raise ValueError(f"Too little independent coverage in {key}")
        path = directory / f"{key}.jsonl"
        with path.open("xb") as output:
            output.writelines(map(encode, batch))
        splits[key] = {"n": len(batch), "cells": cells, "sha256": sha(path)}
    manifest = {
        "sourceSha256": fingerprint,
        "provenance": provenance,
        "n": len(rows),
        "withheld": withheld,
        "splits": splits,
        "transferArea": PRIOR_AREA,
        "eastColumn": EAST_COLUMN,
        "zoom": 17,
        "guardMetres": OUTER_M + 2,
        "supervision": "historical lidar-derived reference",
        "heightVerified": False,
    }
    (directory / "corpus.json").write_bytes(encode(manifest))
    return manifest


def part(directory, manifest, split):
    spec = manifest["splits"][split]
    path = directory / f"{split}.jsonl"
    if sha(path) != spec["sha256"]:
        raise ValueError(f"{split} file changed")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if len(rows) != spec["n"] or len({r["ufi"] for r in rows}) != len(rows):
        raise ValueError(f"{split} membership changed")
    cells = sorted({r["cell"] for r in rows})
    if cells != spec["cells"] or any(
        not c.startswith("z17:") or role(*map(int, c.split(":")[1:])) != split for c in cells
    ):
        raise ValueError(f"{split} geography changed")
    return rows


def publish(directory: Path, parent: Path) -> Path:
    """Atomically publish completed runs. Replays verify every original artifact."""
    dest = parent / sha(directory / "report.json")[:16]
    if dest.exists():
        if any(
            not (dest / p.name).is_file() or sha(p) != sha(dest / p.name)
            for p in directory.iterdir()
        ):
            raise ValueError("Existing run is inconsistent")
    else:
        directory.rename(dest)
    return dest
