"""Build an optional frontage index using only local files. No changes to property data."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path

import cv2
from shapely.geometry import Polygon, shape

from .street_frontage import EAST, NORTH, SOUTH, WEST, Streets, project, to_geo
from .street_surface import RoadPhotos, measure
from .vicmap_archive import ARCHIVE
from .vicmap_streets import read

REGISTER = Path("data/property-register/current.sqlite")
DISTRICT = REGISTER.parent / "mooroolbark" / REGISTER.name
FRONTAGES = REGISTER.with_name("street-frontages.sqlite")
SURVEY = Path("data/vicmap/tree-urban-mooroolbark.sqlite")


def sha(raw):
    return hashlib.sha256(raw.encode()).hexdigest()


def digest(file):
    with file.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def readonly(file):
    return closing(sqlite3.connect(file.resolve().as_uri() + "?mode=ro", uri=True))


@contextmanager
def generation(file):
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=file.parent) as temp:
        target = Path(temp) / file.name
        with closing(sqlite3.connect(target)) as db, db:
            db.execute("PRAGMA user_version=1")
            db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            yield db
            if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError("Index failed consistency check")
        target.chmod(0o600)
        target.replace(file)


def encode(content):
    return json.dumps(content, allow_nan=False, separators=(",", ":"))


def metadata(db, **values):
    db.executemany("INSERT INTO metadata VALUES (?,?)", [(k, encode(v)) for k, v in values.items()])


def segment_details(edge, lot, photos):
    """Preserve supported boundaries when an image is missing or inconclusive."""
    result = {
        "name": edge.name,
        "roadId": edge.road_id,
        "reserveIds": edge.reserve_ids,
        "front": to_geo(edge.segment(0)),
        "length": round(edge.length, 2),
        "trail": to_geo(edge.segment(edge.trail)) if edge.trail is not None else None,
        "strip": None,
    }
    sample = photos.sample(edge) if photos is not None else None
    result["reading"] = "unresolved" if sample is not None else "unavailable"
    evidence = measure(edge, sample)
    if evidence is None:
        return result
    width = evidence["width"]
    # Never add the street to the parcel. Clip even tiny simplification slivers.
    extent = Polygon(edge.band(0, width))
    outside = extent.difference(lot)
    if (
        not isinstance(outside, Polygon)
        or outside.is_empty
        or outside.interiors
        or extent.area - outside.area > 0.01
    ):
        return result
    path = evidence["path"]
    spans = evidence["crossings"]
    result["reading"] = "estimated"
    result["strip"] = {
        **evidence,
        "outline": to_geo(outside.exterior.coords),
        "roadEdge": to_geo(edge.segment(width)),
        "pathOutline": to_geo(edge.band(*path)) if path else None,
        "crossingOutlines": [to_geo(edge.band(0, width, a, b)) for a, b in spans],
    }
    return result


def build(register, target, photos, *, district=False):
    layers, sources = read()
    roads = Streets(layers)
    counts = Counter()
    # A shared site has one boundary even when many unit addresses use it.
    with readonly(register) as src, generation(target) as db:
        db.execute(
            "CREATE TABLE street (key TEXT PRIMARY KEY, details TEXT NOT NULL) WITHOUT ROWID"
        )
        active = (
            " AND r.address_id IN (SELECT pfi FROM official WHERE active AND numbered)"
            if district
            else ""
        )
        rows = src.execute(
            """SELECT s.geometry,count(*) FROM record r JOIN property p
            ON p.id=json_extract(r.property_ids,'$[0]') JOIN surface s ON s.id=p.surface
            WHERE json_array_length(r.property_ids)=1 AND lon BETWEEN ? AND ? AND lat BETWEEN ? AND ?"""
            + active
            + " GROUP BY s.id ORDER BY cast(r.lon*300 as int),r.lat,s.id",
            (WEST, EAST, SOUTH, NORTH),
        )
        for i, (raw, n) in enumerate(rows):
            lot = project(shape(json.loads(raw)))
            segments = [segment_details(edge, lot, photos) for edge in roads.find(lot)]
            if i % 500 == 0:
                print(f"{i} sites checked", dict(counts), flush=True)
            if not segments:
                continue
            counts["sites"] += 1
            counts["addresses"] += n
            counts["edges"] += len(segments)
            if any(s["strip"] for s in segments):
                counts["estimatedSites"] += 1
                counts["estimatedAddresses"] += n
            for segment in segments:
                counts[segment["reading"]] += 1
                strip = segment["strip"]
                if strip:
                    counts["paths"] += int(bool(strip["path"]))
                    counts["crossings"] += len(strip["crossings"])
            db.execute("INSERT INTO street VALUES (?,?)", (sha(raw), encode(segments)))
        if not counts["edges"]:
            raise ValueError("No street matches. Preserving the last index.")
        metadata(
            db,
            sources=sources,
            register=digest(register),
            counts=counts,
            photos=photos.source if photos else None,
            tiles=photos.used if photos else {},
        )
    print(target, dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--roads-only", action="store_true", help="Build frontage lines without photographic widths"
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=ARCHIVE,
    )
    parser.add_argument(
        "--district", action="store_true", help="Use the separate Vicmap Mooroolbark register"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    register = DISTRICT if args.district else REGISTER
    target = args.output or register.with_name(FRONTAGES.name)
    build(
        register,
        target,
        None if args.roads_only else RoadPhotos(args.archive),
        district=args.district,
    )
