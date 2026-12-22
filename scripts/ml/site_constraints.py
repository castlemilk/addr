"""Build optional, read-only planning and cadastral evidence for Site design.

Keep the registered outline fixed for comparisons. Independent mapped parcel
lines can corroborate an outline but never replace it or establish ownership.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import shapely as shp
from shapely.geometry import mapping, shape

from . import flood_planning as planning
from . import site_frontage, vicmap_streets
from . import vicmap_constraints as vic
from .site_analysis import FILES, ROOT, area, geometry, meta, polygonal
from .street_frontage import project
from .street_index import digest, encode, generation, metadata, readonly, sha

OUTPUT = ROOT / "constraints.sqlite"
DISTRICT = "mooroolbark"
ZONE, OVERLAY = "plan_zone", "plan_overlay"
# A geometric consistency check across releases, independent of the source HPU.
# A large discrepancy in either coverage or boundary alignment suppresses lines.
MIN_FIT = 0.98
MAX_SHIFT_M = 0.25


# Live scheme documents checked by council and map code. A new schedule
# must be checked before linking it. Never infer its number from the suffix.
ORDINANCES = {
    "YARRA RANGES": (
        "yran",
        {
            "LDRZ": "32.03",
            "RGZ3": "32.07-s3",
            "GRZ1": "32.08-s1",
            "GRZ2": "32.08-s2",
            "NRZ1": "32.09-s1",
            "IN1Z": "33.01",
            "IN3Z": "33.03",
            "C1Z": "34.01",
            "C2Z": "34.02",
            "GWAZ1": "35.05-s1",
            "PUZ1": "36.01",
            "PUZ2": "36.01",
            "PUZ3": "36.01",
            "PUZ6": "36.01",
            "PPRZ": "36.02",
            "TRZ1": "36.04",
            "TRZ2": "36.04",
            "TRZ3": "36.04",
            "SUZ7": "37.01-s7",
            "ESO1": "42.01-s1",
            "SLO6": "42.03-s6",
            "SLO22": "42.03-s22",
            "SLO23": "42.03-s23",
            "HO243": "43.01-s",
            "HO73": "43.01-s",
            "HO75": "43.01-s",
            "DDO8": "43.02-s8",
            "DDO9": "43.02-s9",
            "DDO11": "43.02-s11",
            "EMO": "44.01",
            "EMO3": "44.01-s3",
            "LSIO": "44.04",
            "SBO": "44.05",
            "BMO": "44.06",
            "BMO1": "44.06-s1",
            "BMO2": "44.06-s2",
            "PAO11": "45.01-s",
            "DCPO1": "45.06-s1",
            "SCO12": "45.12-s",
            "SCO13": "45.12-s",
        },
    ),
    "MAROONDAH": (
        "maro",
        {
            "PPRZ": "36.02",
            "TRZ1": "36.04",
            "VPO1": "42.02-s1",
            "SLO4": "42.03-s4",
            "SCO12": "45.12-s",
        },
    ),
}


def ordinance(council, code):
    scheme, checks = ORDINANCES.get(council, ("", {}))
    clause = checks.get(code)
    if not clause:
        return ""
    return f"https://api.app.planning.vic.gov.au/planning/v2/generate/{scheme}/ordinanceNumber/{clause}"


def valid(raw, *, allow_collapsed=False):
    g = shp.from_geojson(encode(raw))
    repaired = not g.is_valid
    if repaired:
        if allow_collapsed and g.length == 0 and not g.is_empty:
            # WFS may round a tiny polygon to one point. It has no measurable
            # extent. Decline to assess sites at that position.
            return g.centroid, True
        g = polygonal(shp.make_valid(g))
    if g.is_empty or not g.is_valid or g.area <= 0:
        raise ValueError("Unusable mapped area")
    return g, repaired


def control(layer, p):
    if layer in (ZONE, OVERLAY):
        if p["zone_status"] != "g":
            raise ValueError("Check status before including new planning features")
        return (
            p["zone_code"],
            p["lga"],
            p["zone_description"],
            str(p["ufi"]),
            (p["gaz_begin_date"] or "")[:10],
        )
    if layer == vic.BPA:
        date = datetime.strptime(p["gazettal_date"], "%d/%m/%Y").date().isoformat()
        return "BPA", p["lga_name"], "Designated bushfire prone area", p["plan_number"], date
    return "VHR", "", p["site_name"], p["vhr_num"], ""


def coverage_percent(part, lot):
    percent = 100 * part.area / lot.area
    # GEOS can reorder the vertices of identical rings.
    return 100 if percent >= 100 - 1e-9 else percent


def record_coverage(index, key, lot, controls):
    """One whole-site match per code, even across schedule dates and councils."""
    for control in controls:
        code, layer = control["code"], control["layer"]
        name = "Victorian Heritage Register" if code == "VHR" else control["name"]
        option = index.setdefault(code, {"name": name, "layer": layer, "matches": []})
        if layer != option["layer"]:
            raise ValueError(f"Ambiguous layer for {code}")
        # Only share the original site geometry when the two shapes coincide.
        clip = control["geometry"]
        if control["percent"] == 100 and shape(clip).equals(lot):
            clip = None
        option["matches"].append(
            (key, control["areaM2"], control["percent"], clip, control["repairedSourceIds"])
        )


class Planning:
    def __init__(self, layers, window):
        self.window = window
        self.records, self.collapsed, shapes = [], [], []
        for layer in (ZONE, OVERLAY, vic.BPA, vic.HERITAGE):
            for feature in layers[layer]:
                g, repaired = valid(feature["geometry"], allow_collapsed=True)
                if g.geom_type == "Point":
                    self.collapsed.append(g)
                    continue
                # WFS can return an entire council or a distant part of a multipart feature.
                g = polygonal(g.intersection(window))
                if g.is_empty:
                    continue
                self.records.append((layer, *control(layer, feature["properties"]), repaired))
                shp.prepare(g)
                shapes.append(g)
        self.index = shp.STRtree(shapes)

    def for_lot(self, lot):
        if not self.window.covers(lot) or any(lot.distance(p) < 1e-6 for p in self.collapsed):
            return None
        groups, zones = defaultdict(list), []
        for i in sorted(self.index.query(lot)):
            g = self.index.geometries[i]
            part = lot if g.covers(lot) else polygonal(g.intersection(lot))
            if not part.is_empty and area(part) > 1e-7:
                layer, code, council, name, ref, date, repaired = self.records[i]
                groups[layer, code, council, name, date].append((ref, part, repaired))
        # Group only after retaining each council, schedule date and source ID.
        # The district search, site view and exclusions share one union per code.
        by_code = defaultdict(list)
        for (layer, code, council, name, date), records in groups.items():
            g = shp.union_all([part for _, part, _ in records])
            part = {
                "council": council,
                "name": name,
                "gazetted": date,
                "ordinanceUrl": ordinance(council, code),
                "sourceIds": sorted({ref for ref, _, _ in records}),
                "repairedSourceIds": sorted({ref for ref, _, repaired in records if repaired}),
                "areaM2": area(g),
                "geometry": geometry(g),
            }
            by_code[layer, code].append((g, part))
        controls = []
        for (layer, code), rows in by_code.items():
            g, entry = rows[0]
            parts = []
            if len(rows) > 1:
                parts = [part for _, part in rows]
                g = shp.union_all([piece for piece, _ in rows])
                entry = {
                    field: parts[0][field] if len({p[field] for p in parts}) == 1 else ""
                    for field in ("council", "name", "gazetted", "ordinanceUrl")
                }
                entry.update(
                    areaM2=area(g),
                    geometry=geometry(g),
                    sourceIds=sorted({ref for p in parts for ref in p["sourceIds"]}),
                    repairedSourceIds=sorted(
                        {ref for p in parts for ref in p["repairedSourceIds"]}
                    ),
                )
            if layer == ZONE:
                zones.append(g)
            percent = coverage_percent(g, lot)
            controls.append(
                dict(entry, layer=layer, code=code, percent=percent, small=percent < 1, parts=parts)
            )
        controls.sort(
            key=lambda p: (p["layer"] != ZONE, -round(p["areaM2"], 6), p["code"], p["council"])
        )
        return {"controls": controls, "zoneM2": area(shp.union_all(zones))}


def street_edges(lot, details):
    """Recover original vertices between matched endpoints of a simplified frontage."""
    result = []
    for side in details:
        a, b = side["front"]
        ref = project(shp.LineString([a, b]))
        paths = [
            line
            for line in site_frontage.site_paths(lot, a, b, 0.0002)
            if project(line).hausdorff_distance(ref) <= 0.251
        ]
        if len(paths) == 1:
            result.append(
                {
                    "method": "profile",
                    "reservePfis": side["reserveIds"],
                    "boundaryPfis": [],
                    "road": side["name"],
                    "roadId": side["roadId"],
                    "lengthM": project(paths[0]).length,
                    "geometry": mapping(paths[0]),
                }
            )
    return result


def endpoint(p, side):
    lon, lat = p[side + "_survey_x"], p[side + "_survey_y"]
    if lon is None or lat is None:
        return None
    if not (110 < lon < 160 and -45 < lat < -10):
        raise ValueError("Unexpected fieldnote coordinates")
    return {"pfi": p[side + "_pfi"], "lonGda94": lon, "latGda94": lat}


class Cadastre:
    def __init__(self, layers, links):
        self.links = defaultdict(list)
        for row in links:
            self.links[row["property_pfi"]].append(row)
        self.parcels = {}
        for row in layers[vic.PARCEL]:
            p = row["properties"]
            if p["parcel_pfi"] in self.parcels:
                raise ValueError("Check multipart parcel identity")
            self.parcels[p["parcel_pfi"]] = (p, *valid(row["geometry"]))
        boundary = [f for f in layers[vic.BOUNDARY] if f["properties"]["parcel"] == "Y"]
        self.records = [f["properties"] for f in boundary]
        self.index = shp.STRtree(shp.from_geojson([encode(f["geometry"]) for f in boundary]))

    def boundaries(self, parcels):
        # Only lines coincident along their full length with a linked parcel.
        # Same WFS grid for both, no tolerance based on the (older) site outline.
        rings = shp.union_all([g.boundary for g in parcels])
        band = shp.buffer(rings, 1e-9)
        edges, geoms, seen = [], [], set()
        for i in sorted(self.index.query(band, predicate="covers")):
            g = self.index.geometries[i]
            if g.length <= 0 or not g.is_valid:
                continue
            p = self.records[i]
            ends = {side: endpoint(p, side) for side in ("from", "to")}
            seen.update(pt["pfi"] for pt in ends.values() if pt)
            geoms.append(g)
            edges.append(
                {
                    "pfi": p["pfi"],
                    "ufi": p["ufi"],
                    "lengthM": project(g).length,
                    "uncertaintyM": p["horiz_pos_uncertainty"],
                    "disparity": p["survey_disparity"] == "Y",
                    "roadAlignment": p["road_align"] == "Y",
                    "geometry": mapping(g),
                    **ends,
                }
            )
        observed = shp.union_all(geoms)
        missing = rings.difference(observed.buffer(1e-9)) if edges else rings
        return edges, len(seen), project(missing).length

    def for_lot(self, lot, properties):
        linked = defaultdict(list)
        for pid in sorted(properties):
            for link in self.links[pid]:
                linked[link["parcel_pfi"]].append(link)
        parcels, shapes = [], []
        result = {
            "propertyPfis": sorted(properties),
            "parcels": parcels,
            "boundaries": [],
            "fieldnotePoints": 0,
            "cadastreStatus": "incomplete",
        }
        for pid, links in sorted(linked.items()):
            if pid not in self.parcels:
                continue
            p, g, repaired = self.parcels[pid]
            shapes.append(g)
            parcels.append(
                {
                    "pfi": pid,
                    "ufi": p["parcel_ufi"],
                    "sourceRepaired": repaired,
                    "spi": p["spi"] or "",
                    "level": p["z_level"] or "",
                    "uncertaintyM": p["horiz_pos_uncertainty"],
                    "areaM2": area(g),
                    "propertyPfis": [link["property_pfi"] for link in links],
                    "linkUfis": [link["ufi"] for link in links],
                }
            )
        if (
            not properties
            or len(parcels) != len(linked)
            or not all(self.links[k] for k in properties)
        ):
            return result
        merged = shp.union_all(shapes)
        fit = lot.intersection(merged).area / max(lot.area, merged.area)
        result["parcelFitPercent"] = min(100, fit * 100)
        if any(p["level"] != "G" for p in parcels):
            result["cadastreStatus"] = "vertical"
        elif (
            fit < MIN_FIT
            or project(merged.boundary).hausdorff_distance(project(lot.boundary)) > MAX_SHIFT_M
        ):
            result["cadastreStatus"] = "mismatch"
        else:
            for record, g in zip(parcels, shapes, strict=True):
                record["geometry"] = geometry(g)
            edges, count, missing = self.boundaries(shapes)
            result.update(
                boundaries=edges,
                fieldnotePoints=count,
                unmappedBoundaryM=missing,
                cadastreStatus="matched" if missing < 0.01 else "partial",
            )
        return result


def source_details(plans, spatial, joins, streets):
    sources = [
        {
            "layer": layer,
            "url": planning.SOURCES[layer],
            "retrieved": entry["retrieved"][:10],
            "sha256": entry["sha256"],
        }
        for layer, entry in plans[DISTRICT].items()
    ]
    for layer, entry in {**spatial["layers"], vic.LINKS: joins}.items():
        sources.append(
            {
                "layer": layer,
                "url": entry["dataset"],
                "sha256": sha(encode(entry)),
                "retrieved": min(p["retrieved"] for p in entry["pages"])[:10],
            }
        )
    for layer, entry in streets["layers"].items():
        sources.append(
            {
                "layer": layer,
                "url": entry["dataset"],
                "sha256": entry["sha256"],
                "retrieved": entry["fetched"][:10],
            }
        )
    return sources


def build(output=OUTPUT):
    regions, plans = planning.read(full=True)
    spatial, manifest, spatial_version = vic.read()
    links, joins, join_version = vic.read(vic.CACHE / vic.LINKS, vic.relationship_pages)
    window = shp.box(*vic.BOUNDS)
    controls = Planning({**regions[DISTRICT], **spatial}, window)
    cadastral = Cadastre(spatial, links)
    del spatial, regions
    street_data, street_sources = vicmap_streets.read()
    reserves = site_frontage.ReserveEdges(street_data)
    counts = Counter(collapsedFeatures=len(controls.collapsed))
    with ExitStack() as stack:
        db = stack.enter_context(readonly(ROOT / "analysis.sqlite"))
        release = meta(db, "release")
        sources = {
            k: stack.enter_context(readonly(FILES[k])) for k in ("register", "streets", "planning")
        }
        reg = digest(FILES["register"])
        if (
            meta(sources["planning"], "sources") != plans
            or release["planning"] != meta(sources["planning"], "version")
            or reg[:16] != release["register"]
            or meta(sources["streets"], "register") != reg
            or meta(sources["streets"], "sources") != street_sources
            or meta(db, "files")[str(FILES["streets"])] != digest(FILES["streets"])
            or tuple(release["bounds"]) != vic.BOUNDS
            or planning.REGIONS[DISTRICT] != vic.BOUNDS
        ):
            raise ValueError("Rebuild the matched site, planning and street releases")
        pin = {k: release[k] for k in ("register", "planning", "streets")}
        version = sha(
            encode(
                [
                    pin,
                    spatial_version,
                    join_version,
                    digest(Path(__file__)),
                    digest(Path(vic.__file__)),
                    digest(Path(site_frontage.__file__)),
                    digest(FILES["streets"]),
                ]
            )
        )[:24]
        release = {
            **pin,
            "version": version,
            "sources": source_details(plans, manifest, joins, street_sources),
            "credit": planning.CREDIT + ". " + vic.CREDIT + ". " + vicmap_streets.CREDIT + ".",
        }
        names = dict(sources["register"].execute("SELECT pfi,street FROM official"))
        properties = defaultdict(list)
        for key, pid in sources["register"].execute(
            "SELECT surface.geometry,property.id FROM property JOIN surface ON surface.id=property.surface"
        ):
            properties[sha(key)].append(pid.removeprefix("VIC:"))
        with generation(output) as out:
            coverage = {}
            out.execute(
                "CREATE TABLE site (key TEXT PRIMARY KEY, result TEXT NOT NULL, digest TEXT NOT NULL)"
            )
            for key, raw, info in db.execute("SELECT key,lot,info FROM site ORDER BY id"):
                lot = shp.from_geojson(raw)
                site = controls.for_lot(lot)
                if site is None:
                    counts["outside"] += 1
                    continue
                row = (
                    sources["streets"]
                    .execute("SELECT details FROM street WHERE key=?", (key,))
                    .fetchone()
                )
                streets = street_edges(lot, json.loads(row[0])) if row else []
                parcel = cadastral.for_lot(lot, properties[key])
                if not streets:
                    street_names = {names.get(a["id"]) for a in json.loads(info)["addresses"]}
                    edge = reserves.find(lot, parcel, street_names)
                    if edge:
                        streets.append(edge)
                        counts["reserveFrontages"] += 1
                result = encode({**site, **parcel, "streetEdges": streets})
                out.execute(
                    "INSERT INTO site VALUES (?,?,?)", (key, result, sha(version + key + result))
                )
                record_coverage(coverage, key, lot, site["controls"])
                counts["sites"] += 1
                counts[parcel["cadastreStatus"]] += 1
                counts["parcelRepairs"] += sum(p["sourceRepaired"] for p in parcel["parcels"])
                counts["controlRepairs"] += sum(
                    bool(c["repairedSourceIds"]) for c in site["controls"]
                )
                counts["fieldnotes"] += int(parcel["fieldnotePoints"] > 0)
                counts["multiParcel"] += int(len(parcel["parcels"]) > 1)
                counts["frontages"] += int(bool(streets))
                counts["small"] += int(any(p["small"] for p in site["controls"]))
                counts["incompleteZone"] += int(site["zoneM2"] < area(lot) - 0.01)
                counts.update(sorted({p["layer"] for p in site["controls"]}))
            if not counts["sites"]:
                raise ValueError("No supported site outlines")
            release["coverageDigest"] = sha(encode(coverage))
            release["mappedSites"] = counts["sites"]
            counts["codes"] = len(coverage)
            metadata(
                out,
                release=release,
                releaseDigest=sha(encode(release)),
                spatial=spatial_version,
                joins=join_version,
                counts=counts,
                coverage=coverage,
            )
    return {"version": version, **counts}


if __name__ == "__main__":
    print(encode(build()))
