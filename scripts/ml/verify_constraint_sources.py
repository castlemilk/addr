"""Offline cross-check of constraints.sqlite directly against the frozen public downloads."""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import shapely as shp
from shapely.geometry import shape

from . import flood_planning, vicmap_streets
from . import vicmap_constraints as vic
from .site_analysis import FILES, ROOT, area, meta
from .site_constraints import DISTRICT, OUTPUT
from .site_frontage import ReserveEdges
from .street_frontage import project
from .street_index import encode, readonly, sha


def load_sources(db):
    """Refuse to compare different downloaded releases, even with identical row counts."""
    hashes = {item["layer"]: item["sha256"] for item in meta(db, "release")["sources"]}
    districts, manifest = flood_planning.read(full=True)
    for name, item in manifest[DISTRICT].items():
        assert item["sha256"] == hashes[name], name
    spatial, manifest, version = vic.read()
    assert version == meta(db, "spatial")
    for name, item in manifest["layers"].items():
        assert sha(encode(item)) == hashes[name], name
    links, manifest, version = vic.read(vic.CACHE / vic.LINKS, vic.relationship_pages)
    assert version == meta(db, "joins") and sha(encode(manifest)) == hashes[vic.LINKS]
    streets, manifest = vicmap_streets.read()
    for layer, item in manifest["layers"].items():
        assert hashes[layer] == item["sha256"]
    return {**districts[DISTRICT], **spatial, **streets}, links


def raw_matches(layers, outlines):
    """Invert the build. Query all site outlines from each original public feature."""
    keys = list(outlines)
    index = shp.STRtree(list(outlines.values()))
    # The published layers include council-wide multipolygons. Discard geometry
    # beyond the sites, with padding so a cut cannot introduce a new lot edge.
    west, south, east, north = shp.total_bounds(index.geometries)
    extent = west - 0.001, south - 0.001, east + 0.001, north + 0.001
    hits = defaultdict(lambda: defaultdict(list))
    for layer, id_field in [
        ("plan_zone", "ufi"),
        ("plan_overlay", "ufi"),
        (vic.BPA, "plan_number"),
        (vic.HERITAGE, "vhr_num"),
    ]:
        for row in layers[layer]:
            attrs = row["properties"]
            if layer == vic.BPA:
                code = "BPA"
            elif layer == vic.HERITAGE:
                code = "VHR"
            else:
                code = attrs["zone_code"]
            feature = shape(row["geometry"])
            repaired = not feature.is_valid
            if repaired:
                feature = shp.make_valid(feature)
            if feature.area == 0:
                continue
            cropped = shp.clip_by_rect(feature, *extent)
            if cropped.is_empty:
                continue
            if cropped.is_valid:
                feature = cropped
            shp.prepare(feature)
            for i in index.query(feature, predicate="intersects"):
                key = keys[i]
                lot = outlines[key]
                if feature.covers(lot):
                    part = lot
                else:
                    x, y, u, v = lot.bounds
                    nearby = shp.clip_by_rect(
                        feature, x - 0.0001, y - 0.0001, u + 0.0001, v + 0.0001
                    )
                    part = lot.intersection(nearby if nearby.is_valid else feature)
                if area(part) > 1e-7:
                    hits[key][layer, code].append((str(attrs[id_field]), part, repaired))
        print("Checked source layer", layer, len(layers[layer]), "features", flush=True)
    return hits


def check_controls(expected, actual):
    assert len(actual) == len(expected)
    for control in actual:
        pieces = expected[control["layer"], control["code"]]
        refs = {ref for ref, _, _ in pieces}
        repairs = {ref for ref, _, repaired in pieces if repaired}
        assert set(control["sourceIds"]) == refs
        assert set(control["repairedSourceIds"]) == repairs
        parts = control["parts"] or [control]
        assert {ref for part in parts for ref in part["sourceIds"]} == refs
        for part in parts:
            assert set(part["repairedSourceIds"]) == repairs.intersection(part["sourceIds"])
        raw = shp.union_all([g for _, g, _ in pieces])
        assert abs(area(raw) - control["areaM2"]) < 1e-5
        assert area(raw.symmetric_difference(shape(control["geometry"]))) < 1e-5


def check_lines(row, lines):
    points = set()
    for edge in row["boundaries"]:
        source = lines[edge["ufi"]]
        attrs = source["properties"]
        assert attrs["pfi"] == edge["pfi"] and attrs["parcel"] == "Y"
        assert attrs["horiz_pos_uncertainty"] == edge["uncertaintyM"]
        assert (attrs["survey_disparity"] == "Y") == edge["disparity"]
        assert (attrs["road_align"] == "Y") == edge["roadAlignment"]
        assert source["geometry"]["coordinates"] == edge["geometry"]["coordinates"]
        for side in ("from", "to"):
            x, y = attrs[side + "_survey_x"], attrs[side + "_survey_y"]
            if x is None or y is None:
                assert edge[side] is None
                continue
            pfi = attrs[side + "_pfi"]
            assert edge[side] == {"pfi": pfi, "lonGda94": x, "latGda94": y}
            points.add(pfi)
    assert row["fieldnotePoints"] == len(points)


class StreetAudit:
    def __init__(self, layers):
        self.roads = {f["properties"]["pfi"]: f for f in layers["tr_road"]}
        self.reserves = {f["properties"]["pfi"]: f for f in layers["road_casement_polygon"]}
        self.matcher = ReserveEdges(layers)

    def check(self, site, lot, names, counts):
        streets = site["streetEdges"]
        if not streets:
            return
        counts["frontages"] += 1
        exterior = shp.union_all([g.exterior for g in shp.get_parts(lot)])
        for edge in streets:
            path = shape(edge["geometry"])
            assert exterior.covers(path)
            assert abs(project(path).length - edge["lengthM"]) < 1e-6
            road = self.roads[edge["roadId"]]
            assert road["properties"]["ezi_road_name"] == edge["road"]
            assert edge["reservePfis"] and all(k in self.reserves for k in edge["reservePfis"])
            if edge["method"] == "profile":
                assert not edge["boundaryPfis"]
                continue
            assert edge["method"] == "roadReserve" and len(streets) == 1
            assert names == {edge["road"]} and site["cadastreStatus"] == "matched"
            [pfi] = edge["reservePfis"]
            feature = self.reserves[pfi]
            assert feature["properties"]["intersection"] == "N"
            assert feature["properties"]["z_level"] == "G"
            reserve = shape(feature["geometry"])
            assert reserve.intersection(shape(road["geometry"])).length > 0
            sources = [b for b in site["boundaries"] if b["roadAlignment"]]
            assert not any(b["disparity"] for b in sources)
            assert edge["boundaryPfis"] == sorted(b["pfi"] for b in sources)
            shared = shp.union_all([shape(b["geometry"]) for b in sources])
            assert reserve.boundary.covers(shared)
            error = shp.hausdorff_distance(project(path), project(shared), densify=0.125)
            assert error <= 0.1
            counts["reserveFrontages"] += 1

        # On sites with an earlier frontage, hide it and try the other method.
        # An agreement must recover both the name and the actual site path.
        if all(edge["method"] == "profile" for edge in streets):
            alternate = self.matcher.find(lot, site, names)
            if alternate:
                path = shape(alternate["geometry"])
                assert all(s["road"] == alternate["road"] for s in streets)
                assert all(path.covers(shape(s["geometry"])) for s in streets)
                counts["corroboratedProfiles"] += 1


def main():
    with readonly(OUTPUT) as index, readonly(ROOT / "analysis.sqlite") as sites:
        layers, joins = load_sources(index)
        outlines = {
            key: shp.from_geojson(raw) for key, raw in sites.execute("SELECT key,lot FROM site")
        }
        streets = StreetAudit(layers)
        hits = raw_matches(layers, outlines)
        properties = defaultdict(set)
        with readonly(FILES["register"]) as register:
            official = dict(register.execute("SELECT pfi,street FROM official"))
            names = {
                key: {official[a["id"]] for a in json.loads(info)["addresses"]}
                for key, info in sites.execute("SELECT key,info FROM site")
            }
            for pid, geometry in register.execute(
                "SELECT property.id,geometry FROM surface JOIN property ON property.surface=surface.id"
            ):
                properties[sha(geometry)].add(pid.removeprefix("VIC:"))
        links = defaultdict(dict)
        for entry in joins:
            links[entry["property_pfi"]][entry["parcel_pfi"]] = entry["ufi"]
        parcels = {f["properties"]["parcel_pfi"]: f for f in layers[vic.PARCEL]}
        lines = {f["properties"]["ufi"]: f for f in layers[vic.BOUNDARY]}
        counts = Counter()
        for key, raw in index.execute("SELECT key,result FROM site"):
            row = json.loads(raw)
            try:
                check_controls(hits[key], row["controls"])
                assert set(row["propertyPfis"]) == properties[key]
                linked = {p for prop in properties[key] for p in links[prop]} & parcels.keys()
                assert {p["pfi"] for p in row["parcels"]} == linked
                for p in row["parcels"]:
                    source = parcels[p["pfi"]]
                    assert p["ufi"] == source["properties"]["parcel_ufi"]
                    assert p["linkUfis"] == [links[prop][p["pfi"]] for prop in p["propertyPfis"]]
                    original = shape(source["geometry"])
                    assert p["sourceRepaired"] == (not original.is_valid)
                    counts["parcelRepairs"] += int(not original.is_valid)
                    if p.get("geometry"):
                        if original.is_valid:
                            assert shape(p["geometry"]).equals(original)
                        else:
                            # Some source rings cross themselves. Compare all polygon
                            # pieces after repair. Collapsed segments have no land area.
                            repaired = shp.make_valid(original)
                            assert area(shape(p["geometry"]).symmetric_difference(repaired)) < 1e-8
                            counts["displayedParcelRepairs"] += 1
                check_lines(row, lines)
                streets.check(row, outlines[key], names[key], counts)
            except (AssertionError, KeyError) as exc:
                raise AssertionError(f"Source mismatch for site {key}") from exc
            counts.update(
                sites=1,
                matches=len(row["controls"]),
                controlRepairs=sum(bool(c["repairedSourceIds"]) for c in row["controls"]),
                parcels=len(row["parcels"]),
                lines=len(row["boundaries"]),
                fieldnotePoints=row["fieldnotePoints"],
            )
        manifest = meta(index, "counts")
        assert counts["sites"] + manifest.get("outside", 0) == len(outlines)
        for field in ("parcelRepairs", "controlRepairs", "frontages", "reserveFrontages"):
            assert counts[field] == manifest[field]
        print("Frozen source checks, counting records per site", dict(counts))


if __name__ == "__main__":
    main()
