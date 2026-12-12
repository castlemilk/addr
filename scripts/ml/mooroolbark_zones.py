"""Whole-property planning context for sampling roofs by site use."""

from collections import defaultdict

from shapely import STRtree
from shapely.geometry import box, shape
from shapely.ops import unary_union

from . import property_register as reg
from .property_register_sources import SOURCES


def category(group):
    if group in {"GRZ", "NRZ", "RGZ", "LDRZ", "R1Z", "R2Z", "R3Z", "RLZ"}:
        return "residential"
    if group in {"C1Z", "C2Z", "C3Z"}:
        return "commercial"
    if group in {"IN1Z", "IN2Z", "IN3Z"}:
        return "industrial"
    if group == "PUZ2":
        return "education"
    if group == "MUZ":
        return "mixed_use"
    return "other"


def classify(lot, zones):
    parts = defaultdict(list)
    codes = set()
    for kind, code, polygon in zones:
        clipped = lot.intersection(polygon)
        if clipped.area > 0:
            parts[kind].append(clipped)
            if clipped.area >= lot.area * 0.01:
                codes.add(code)
    shares = sorted(
        ((min(1, unary_union(items).area / lot.area), k) for k, items in parts.items()),
        reverse=True,
    )
    if not shares:
        return "uncovered", 0, []
    share, label = shares[0]
    if share < 0.9 or any(v >= 0.1 for v, _ in shares[1:]):
        label = "split_or_partial"
    return label, share, sorted(codes)


def index_zones(db, folder, props, properties, boundary):
    paths = sorted(folder.glob("vic-zone-*.json.gz"))
    if len(paths) != 1:
        raise ValueError("Use one VicPlan zoning capture covering Mooroolbark.")
    path = paths[0]
    data = reg.read_json(path)
    if (
        not data.get("complete")
        or not data.get("features")
        or data["count"] != len(data["features"])
        or data.get("url") != SOURCES["vic-zone"][0]
        or not box(*data["bounds"]).covers(boundary)
    ):
        raise ValueError("Incomplete VicPlan zone capture.")
    db.execute(
        "INSERT INTO source VALUES (?,?,?,?,?,?)",
        (
            path.name,
            "VicPlan Planning Scheme Zones",
            data["fetched_at"],
            data["url"],
            reg.digest(path),
            reg.pack(data["bounds"]),
        ),
    )
    zones = []
    for f in data["features"]:
        p = f["properties"]
        if p["ZONE_STATUS"].lower() != "g":
            continue
        polygon = reg.valid_polygon(shape(f["geometry"]))
        if polygon is None:
            raise ValueError("Unusable gazetted planning zone polygon.")
        zones.append((category(p["ZONE_CODE_GROUP"]), p["ZONE_CODE"], polygon))
    tree = STRtree([z[-1] for z in zones])
    for i in sorted({props.surface_of[p] for p in properties if p in props.surface_of}):
        lot = props.shapes[i]
        context, share, codes = classify(
            lot, (zones[int(j)] for j in tree.query(lot, predicate="intersects"))
        )
        db.execute(
            "INSERT INTO site_zone VALUES(?,?,?,?,?)",
            (i, context, share, reg.pack(codes), path.name),
        )
