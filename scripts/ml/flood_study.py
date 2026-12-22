"""Read the reviewed, private Melbourne Water snapshot. Never download or publish it.

The envelope, IDs, columns and files form one release. Replace these pins together
only after reviewing completeness, semantics, geometry repairs and permitted use.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import shapely as shp
from shapely.geometry import shape

from .flood_planning import polygons
from .street_frontage import X, Y
from .street_index import digest
from .vicmap_streets import BOUNDS

URL = "https://spatial.planning.vic.gov.au/server/rest/services/planning_flood_control/MapServer/11"
WINDOW = (145.294, -37.8055, 145.3564, -37.7555)
PINS = {
    "ids.json": "2785daf9b75f7fb625d24fbefbfcc9c4d815d98f289117defb29cfd8273a133e",
    "attrs.json": "bac8419d00598c5534969578224a22ce901ef6d9a0b7315115d5b262bedced22",
    "extents.geojson": "6baf9b36d4786fee9faa313e6d57e34dc2de6b031d523ad8c8e0ecc04cbf60dc",
}


def day(ms):
    return datetime.fromtimestamp(ms / 1000, UTC).date().isoformat() if ms is not None else None


def checked_features(ids, attrs, data):
    keys = ids["objectIds"]
    expected = {f["attributes"]["OBJECTID"]: f["attributes"] for f in attrs["features"]}
    if (
        any(payload.get("exceededTransferLimit") for payload in (ids, attrs, data))
        or data["type"] != "FeatureCollection"
        or not keys
        or len(keys) != len(set(keys))
        or len(attrs["features"]) != len(keys)
        or sorted(expected) != sorted(keys)
        or sorted(keys) != sorted(f["properties"]["OBJECTID"] for f in data["features"])
    ):
        raise ValueError("Incomplete or duplicate 1% AEP study results")
    for feature in data["features"]:
        p = feature["properties"]
        if (
            p != expected[p["OBJECTID"]]
            or p["MODELLING_SCENARIO"] != "Existing Condition"
            or p["FLOOD_EVENT"] != "1PCT"
            or p["FLOOD_TYPE"] not in ("Underground Drains", "Waterways")
            or feature["geometry"]["type"] not in ("Polygon", "MultiPolygon")
        ):
            raise ValueError("Unexpected study attributes or geometry")
        yield p, shape(feature["geometry"])


def tiles(geometry):
    """Bound GEOS work on long waterways. Reunite pieces before measuring."""
    for piece in polygons(geometry):
        if shp.get_num_coordinates(piece) < 900:
            yield piece
            continue
        west, south, east, north = piece.bounds
        scale = 400
        for x in range(math.floor(west * scale), math.ceil(east * scale)):
            for y in range(math.floor(south * scale), math.ceil(north * scale)):
                box = shp.box(x / scale, y / scale, (x + 1) / scale, (y + 1) / scale)
                yield from polygons(piece.intersection(box))


class Study:
    @classmethod
    def load(cls, directory):
        if tuple(BOUNDS) != WINDOW or any(digest(directory / name) != pin for name, pin in PINS.items()):
            raise ValueError("The study files or search window differ from the reviewed release")
        return cls(checked_features(*(json.loads((directory / name).read_bytes()) for name in PINS)))

    def __init__(self, features):
        self.window = shp.box(*WINDOW)
        self.sources = {}
        self.ids = []
        pieces = []
        for p, layer in features:
            fid = p["OBJECTID"]
            repaired = not layer.is_valid
            if repaired:
                fixed = shp.make_valid(layer)
                if abs(fixed.area - shp.make_valid(layer, method="structure").area) * X * Y > 0.05:
                    raise ValueError(f"Review ambiguous polygon repair for {fid}")
                layer = fixed
            self.sources[fid] = {
                "objectId": fid, "studyId": p["STUDY_FID"], "name": p["STUDY_NAME"],
                "date": day(p["STUDY_DATE"]), "accepted": day(p["ACCEPTED_ON"]),
                "source": p["FLOOD_TYPE"], "repaired": repaired,
            }
            for part in tiles(layer.intersection(self.window)):
                self.ids.append(fid)
                pieces.append(part)
        self.index = shp.STRtree(pieces)

    def for_lot(self, lot):
        if not self.window.covers(lot):
            return None, []
        parts, ids = [], set()
        for j in self.index.query(lot, predicate="intersects"):
            clip = lot.intersection(self.index.geometries[j])
            if clip.area > 0:
                parts.extend(polygons(clip))
                ids.add(self.ids[j])
        merged = shp.union_all(parts)
        if merged.area * X * Y < 0.01:
            return shp.Polygon(), []
        return merged, [self.sources[i] for i in sorted(ids)]
