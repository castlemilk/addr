"""Select public Vicmap Position references for comparing local terrain.

Use the adjusted MGA2020 coordinates for every selected mark. Some feature
geometries are closer to the older MGA94 position. Heights refer to the mark,
which may be above or below ground. Never add them to the terrain inputs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import math
import re
from pathlib import Path

from pyproj import Transformer

from .rainfall import ROOT, encode, write_file
from .vicmap_streets import BOUNDS, feature_pages

FOLDER = ROOT / "position"
CACHE = FOLDER / "source"
OUTPUT = FOLDER / "marks.json"
MGA = Transformer.from_crs("EPSG:7855", "EPSG:7844", always_xy=True)
LAYER = "smes_full"


def number(value):
    n = float(value)
    if not math.isfinite(n):
        raise ValueError("Invalid measurement")
    return n


def date(value):
    return dt.date.fromisoformat(value.removesuffix("Z")).isoformat()


def record(row):
    p = row["properties"]
    if p["status"] != "OK" or p["ahd_height"] is None:
        return None
    if p["scn_gda"] != "YES" or p["gda2020_technique"] != "ADJUSTED" or not p["gda2020_uncertainty"]:
        return None
    uncertainty = number(p["gda2020_uncertainty"])
    if not 0 < uncertainty <= .1:
        return None

    # SMES records include historical, superseded and approximate positions.
    # Require a locally plausible published grid coordinate and identity.
    ufi, mark_id = p["ufi"], p["mark_id"]
    if not (isinstance(ufi, int) and ufi > 0 and isinstance(mark_id, int) and mark_id > 0
            and re.fullmatch(r"[0-9]{9}", p["nine_figure_no"]) and p["name"].strip()
            and p["mga2020_zone"] == 55 and row["id"].startswith(LAYER + ".")
            and row["geometry"]["type"] == "Point"):
        raise ValueError(f"Invalid survey mark {ufi}")
    east, north = number(p["mga2020_easting"]), number(p["mga2020_northing"])
    lon, lat = MGA.transform(east, north, errcheck=True)
    x, y = row["geometry"]["coordinates"]
    west, south, right, top = BOUNDS
    if not (west-.0001 <= lon <= right+.0001 and south-.0001 <= lat <= top+.0001
            and abs(number(x)-lon) < .0001 and abs(number(y)-lat) < .0001):
        raise ValueError(f"Check coordinates for survey mark {ufi}")
    # The SMES symbol separates horizontal adjustment from height status.
    # Both SCT and SST have adj_ahd=NO. Only the former is levelled.
    symbol = p.get("symbol")
    if symbol not in ("ASCT", "SCT", "SST") or p.get("adj_ahd") != ("YES" if symbol == "ASCT" else "NO"):
        raise ValueError(f"Check SMES symbol and AHD adjustment for survey mark {ufi}")
    height = number(p["ahd_height"])
    if not 0 < height < 1000 or not p["ahd_technique"]:
        raise ValueError(f"Check height for survey mark {ufi}")
    mark = {
        "ufi": ufi, "markId": mark_id, "number": p["nine_figure_no"], "name": " ".join(p["name"].split()),
        "lon": round(lon, 9), "lat": round(lat, 9), "eastingM": east, "northingM": north,
        "positionDate": date(p["gda2020_published_date"]), "horizontalUncertaintyM": uncertainty,
        "smesSymbol": symbol, "heightAhdM": height, "heightTechnique": p["ahd_technique"].strip(),
    }
    # A missing offset or precision is unknown. An explicit zero is meaningful.
    for key, field, convert in (
        ("heightOrder", "v_order", str.strip), ("heightSource", "ahd_source", str.strip),
        ("heightDate", "ahd_published_date", date), ("verticalUncertaintyM", "v_uncertainty", number),
        ("groundToMarkM", "ground_to_mark_offset_m", number),
    ):
        if p.get(field) is not None and str(p[field]).strip():
            mark[key] = convert(p[field])
    return mark


def build(cache: Path = CACHE, output: Path = OUTPUT, download=False):
    cache.mkdir(parents=True, exist_ok=True)
    rows, pages = feature_pages(LAYER, cache, download, BOUNDS)
    marks = [mark for row in rows if (mark := record(row)) is not None]
    if not marks or any(len({m[k] for m in marks}) != len(marks) for k in ("ufi", "markId", "number")):
        raise ValueError("Missing or duplicate survey control marks")
    raw = encode({"schema": 2, "bounds": BOUNDS, "pages": pages, "marks": marks})
    checksum = hashlib.sha256(raw).hexdigest()
    write_file(output, raw)
    write_file(output.with_suffix(".sha256"), checksum.encode())
    print(f"{len(marks)} selected survey marks from {len(rows)} Vicmap Position records · {checksum[:24]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    build(download=parser.parse_args().download)
