"""Find supported boundaries between a mapped lot and a named public road.

Work in local east/north metres. A casement, a road axis and an image edge
serve different purposes. No axis offset is a substitute for a kerb reading.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, radians

import numpy as np
from shapely import STRtree, get_parts, union_all
from shapely.affinity import affine_transform
from shapely.geometry import LineString, Polygon, shape
from shapely.geometry.polygon import orient

from .vicmap_streets import BOUNDS

WEST, SOUTH, EAST, NORTH = BOUNDS
LON, LAT = (WEST + EAST) / 2, (SOUTH + NORTH) / 2
Y = 40075016.68557849 / 360
X = Y * cos(radians(LAT))
# Local planar scale changes by less than 0.04% over this extract.
ORIGIN = np.array([LON, LAT])
SCALE = np.array([X, Y])


def project(geometry):
    return affine_transform(geometry, [X, 0, 0, Y, -LON * X, -LAT * Y])


def to_geo(points):
    return (np.asarray(points) / SCALE + ORIGIN).round(9).tolist()


@dataclass
class Frontage:
    start: np.ndarray
    along: np.ndarray
    length: float
    name: str
    road_id: int
    reserve_ids: list[str]
    distance: float
    drift: float
    trail: float | None
    arterial: bool

    @property
    def normal(self):
        # Right side of a counter-clockwise outer ring is outside the lot.
        return np.array([self.along[1], -self.along[0]])

    def xy(self, u, v):
        return (
            self.start
            + np.asarray(u)[..., None] * self.along
            + np.asarray(v)[..., None] * self.normal
        )

    def band(self, near, far, start=0.0, end=None):
        stop = self.length if end is None else end
        return self.xy([start, stop, stop, start, start], [near, near, far, far, near])

    def segment(self, depth):
        return self.xy([0, self.length], depth)

    def data(self):
        return {**vars(self), "start": self.start.tolist(), "along": self.along.tolist()}

    @classmethod
    def restore(cls, record):
        return cls(
            **{**record, "start": np.array(record["start"]), "along": np.array(record["along"])}
        )


class Streets:
    def __init__(self, layers):
        self.reserve = []
        self.ids = []
        for item in layers["road_casement_polygon"]:
            prop = item["properties"]
            if prop["z_level"] != "G" or prop["intersection"] == "Y":
                continue
            geom = project(shape(item["geometry"]))
            if geom.is_valid and not geom.is_empty:
                self.reserve.append(geom)
                self.ids.append(str(prop["pfi"]))
        self.edges = STRtree(self.reserve)
        self.lines, self.properties = [], []
        for item in layers["tr_road"]:
            p = item["properties"]
            if p["road_status"] != "O" or p["feature_type_code"] not in ("road", "trail"):
                continue
            geom = project(shape(item["geometry"]))
            if geom.is_valid and not geom.is_empty:
                self.lines.append(geom)
                self.properties.append(p)
        self.network = STRtree(self.lines)

    def crossings(self, edge):
        """Intersect perpendicular transects with actual line segments, never their extensions."""
        stations = np.linspace(0.07, 0.93, 7) * edge.length
        search = Polygon(edge.band(0, 38))
        roads = {}
        trails = []
        for k in self.network.query(search, predicate="intersects"):
            p = self.properties[k]
            trail = p["feature_type_code"] == "trail"
            name = p["ezi_road_name"]
            if not trail and (
                not name
                or name == "UNNAMED"
                or p["road_seal"] != "1"
                or p["vehicular_access"] != "1"
                or p["div_rd"] in ("DD", "DS")
            ):
                continue
            coords = np.asarray(self.lines[k].coords)[:, :2] - edge.start
            uv = coords @ np.stack([edge.along, edge.normal], axis=1)
            for (a, b), (c, d) in zip(uv[:-1], uv[1:], strict=True):
                if abs(c - a) < 0.01 or abs(d - b) > 0.28 * abs(c - a):
                    continue
                depth = b + (stations - a) * (d - b) / (c - a)
                ok = (
                    (stations >= min(a, c))
                    & (stations <= max(a, c))
                    & (depth >= (0.4 if trail else 4.5))
                    & (depth <= 38)
                )
                if trail:
                    trails.extend(depth[ok])
                elif ok.any():
                    profile, info = roads.setdefault(name, (np.full(len(stations), np.inf), []))
                    profile[ok] = np.minimum(profile[ok], depth[ok])
                    info.append((int(ok.sum()), int(p["pfi"]), int(p["class_code"])))
        options = []
        for name, (profile, info) in roads.items():
            ok = np.isfinite(profile)
            if ok.sum() < 6:
                continue
            avg = float(np.median(profile[ok]))
            trend = np.polyfit(stations[ok], profile[ok], 1)
            if (
                abs(trend[0]) > 0.19
                or np.max(abs(profile[ok] - np.polyval(trend, stations[ok]))) > 0.85
                or avg < 5.2
            ):
                continue
            _, code, rank = max(info)
            options.append((avg, name, code, float(trend[0]), rank))
        if not options:
            return False
        edge.distance, edge.name, edge.road_id, edge.drift, rank = min(options)
        edge.arterial = rank <= 3
        if len(trails) >= 5 and np.ptp(trails) < 2 and max(trails) < edge.distance - 2:
            edge.trail = float(np.median(trails))
        return True

    def find(self, lot):
        """Match straight sections only, keeping distinct supported street sides at corners."""
        if lot.is_empty or not lot.is_valid or lot.area > 16000:
            return []
        candidates = []
        for parcel in get_parts(lot):
            if not isinstance(parcel, Polygon):
                continue
            points = np.asarray(orient(parcel.simplify(0.25), sign=1).exterior.coords)[:, :2]
            for a, b in zip(points[:-1], points[1:], strict=True):
                length = float(np.linalg.norm(b - a))
                if not 5 <= length <= 115:
                    continue
                edge = Frontage(a, (b - a) / length, length, "", 0, [], 0, 0, None, False)
                line = LineString([a, b])
                ids = self.edges.query(line, predicate="dwithin", distance=0.55)
                if not len(ids):
                    continue
                adjacent = [i for i in ids if self.reserve[i].boundary.distance(line) < 0.55]
                if not adjacent:
                    continue
                land = union_all([self.reserve[i] for i in adjacent])
                # Reject a near corner, a rear boundary, or a reserve separated by private land.
                if (
                    land.intersection(Polygon(edge.band(0.50, 2.0))).area < length * 1.5 * 0.95
                    or land.intersection(Polygon(edge.band(-1, -0.5))).area > length * 0.04
                    or not self.crossings(edge)
                ):
                    continue
                band = Polygon(edge.band(0, edge.distance))
                if (
                    land.intersection(band).area < band.area * 0.96
                    or lot.intersection(band).area > 0.01 * band.area
                ):
                    continue
                edge.reserve_ids = [
                    self.ids[i]
                    for i in sorted(adjacent)
                    if self.reserve[i].intersection(band).area > 1
                ]
                if edge.reserve_ids:
                    candidates.append(edge)
        supported = []
        for edge in sorted(candidates, key=lambda c: -c.length):
            # Never double-count when two projections converge at an inside corner.
            if any(
                Polygon(edge.band(0, edge.distance))
                .intersection(Polygon(c.band(0, c.distance)))
                .area
                > 0.5
                for c in supported
            ):
                continue
            supported.append(edge)
        return supported
