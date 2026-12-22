"""Match a road reserve to an exterior site path when no street profile is available."""

import numpy as np
import shapely as shp
from shapely.geometry import mapping, shape

from .street_frontage import SCALE, project

# Cadastral layers supplied to six decimals of a degree can move a vertex
# about 7 cm on this grid. Test both complete paths as well as their ends.
ALIGNMENT_M = 0.10


def site_paths(lot, a, b, snap_m):
    """Both directions around an exterior. Never bridge holes or separate pieces."""
    for part in shp.get_parts(lot):
        ring = np.asarray(part.exterior.coords)[:-1, :2]
        start, end = [
            np.flatnonzero(np.linalg.norm((ring - p) * SCALE, axis=1) < snap_m) for p in (a, b)
        ]
        if len(start) != 1 or len(end) != 1 or start[0] == end[0]:
            continue
        for step in (1, -1):
            count = (step * (end[0] - start[0])) % len(ring)
            indices = (start[0] + step * np.arange(count + 1)) % len(ring)
            yield shp.LineString(ring[indices])


def named_roads(layers):
    roads = [
        row
        for row in layers["tr_road"]
        if row["properties"]["feature_type_code"] == "road"
        and row["properties"]["road_status"] == "O"
    ]
    lines = shp.STRtree([shape(row["geometry"]) for row in roads])
    for row in layers["road_casement_polygon"]:
        attrs = row["properties"]
        if attrs["z_level"] != "G" or attrs["intersection"] != "N":
            continue
        reserve = shape(row["geometry"])
        if not reserve.is_valid or reserve.is_empty:
            continue
        # Reject junctions and ambiguous names. A point of contact at the
        # end of a road does not attach the neighbouring road to the reserve.
        segments = []
        for i in lines.query(reserve, predicate="intersects"):
            segment = project(lines.geometries[i].intersection(reserve))
            if segment.length >= 1:
                segments.append((roads[i]["properties"], segment))
        names = {p["ezi_road_name"] for p, _ in segments}
        if len(names) != 1 or not all(names) or "UNNAMED" in names:
            continue
        if any(
            p["road_seal"] != "1" or p["vehicular_access"] != "1" or p["div_rd"] in ("DD", "DS")
            for p, _ in segments
        ):
            continue
        axis = shp.union_all([line for _, line in segments])
        if axis.length >= 5:
            yield reserve, (attrs["pfi"], names.pop(), axis, segments)


class ReserveEdges:
    """Use road alignment as a cross-check, never as a frontage by itself."""

    def __init__(self, layers):
        polygons, self.records = [], []
        for polygon, record in named_roads(layers):
            polygons.append(polygon)
            self.records.append(record)
        self.index = shp.STRtree(polygons)

    def find(self, lot, cadastre, street_names):
        if cadastre["cadastreStatus"] != "matched" or len(street_names) != 1:
            return None
        edges = [e for e in cadastre["boundaries"] if e["roadAlignment"]]
        if not edges or any(e["disparity"] for e in edges):
            return None
        alignment = shp.line_merge(shp.MultiLineString([shape(e["geometry"]) for e in edges]))
        if alignment.geom_type != "LineString" or not alignment.is_simple or alignment.is_closed:
            return None

        # The approved line and casement are on the same source grid.
        # Require exact coincidence there, including all intermediate segments.
        hits = [
            i
            for i in self.index.query(alignment, predicate="covered_by")
            if self.index.geometries[i].boundary.covers(alignment)
        ]
        if len(hits) != 1:
            return None
        [i] = hits
        pfi, name, axis, segments = self.records[i]
        ref = project(alignment)
        if (
            name not in street_names
            or not 5 <= ref.length <= 115
            or ref.distance(axis) < 4.5
            or not axis.buffer(38).covers(ref)
        ):
            return None

        # The older site outline can differ by a fraction of a metre. The
        # reserve must lie outside it apart from the small shared-edge band.
        band = ref.buffer(ALIGNMENT_M)
        overlap = self.index.geometries[i].intersection(lot)
        if not overlap.is_empty and not band.covers(project(overlap)):
            return None
        paths = []
        for path in site_paths(lot, alignment.coords[0], alignment.coords[-1], ALIGNMENT_M):
            real = project(path)
            if (
                abs(real.length - ref.length) <= 0.25
                and band.covers(real)
                and real.buffer(ALIGNMENT_M).covers(ref)
            ):
                paths.append(path)
        if len(paths) != 1:
            return None
        [path] = paths
        _, road_id = min((ref.distance(line), int(p["pfi"])) for p, line in segments)
        return {
            "method": "roadReserve",
            "road": name,
            "roadId": road_id,
            "reservePfis": [pfi],
            "boundaryPfis": sorted(e["pfi"] for e in edges),
            "geometry": mapping(path),
            "lengthM": project(path).length,
        }
