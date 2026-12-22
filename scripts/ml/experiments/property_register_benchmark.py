"""Compare mapped building candidates with existing addressed reference outlines and stage a diverse field review."""

import argparse
import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict, deque
from contextlib import closing
from pathlib import Path
from urllib.parse import urlencode

from shapely import STRtree
from shapely.geometry import Point, shape

from scripts.ml.property_register import DEST
from scripts.ml.tiles import lonlat_to_tile_xy


def score(db, ids, reference):
    if len(ids) != 1:
        return {"result": "unresolved", "iou": None}
    row = db.execute("SELECT geometry FROM footprint WHERE id=?", (ids[0],)).fetchone()
    polygon = shape(json.loads(row[0]))
    iou = polygon.intersection(reference).area / polygon.union(reference).area
    return {"result": "match" if iou >= 0.5 else "different_outline", "iou": round(iou, 4)}


def compare(db, root):
    source = root / "data/reviews/eyes/eyes.sqlite"
    db.row_factory = sqlite3.Row
    with closing(sqlite3.connect(f"file:{source}?mode=ro", uri=True)) as refs:
        rows = refs.execute("""SELECT address_id,ref_id,tier,spatial_group,payload FROM "references"
                 WHERE tier IN ('T1','T2') AND address_id IS NOT NULL ORDER BY address_id,ref_id""").fetchall()
    results = []
    for aid, refid, tier, group, raw in rows:
        ref = json.loads(raw)
        if ref.get("object_kind") != "building" or not ref.get("geometry_wgs84"):
            continue
        record = db.execute("SELECT * FROM record WHERE address_id=?", (aid,)).fetchone()
        if record is None:
            continue
        reference = shape(ref["geometry_wgs84"])
        candidates = [
            r[0]
            for r in db.execute(
                """SELECT DISTINCT footprint FROM intersection i JOIN property p ON p.surface=i.surface
          WHERE p.id IN (SELECT value FROM json_each(?)) AND supported=1""",
                (record["property_ids"],),
            )
        ]
        results.append(
            {
                "address_id": aid,
                "reference_id": refid,
                "tier": tier,
                "group": group,
                "reference_provenance": ref.get("provenance"),
                "mapping_status": record["status"],
                "pin_in_footprint": score(db, json.loads(record["pin_footprints"]), reference),
                "named_property": score(
                    db,
                    candidates if record["status"] == "one_building_candidate" else [],
                    reference,
                ),
            }
        )
    runs = {
        k: dict(Counter(r[k]["result"] for r in results))
        for k in ("pin_in_footprint", "named_property")
    }
    return {
        "threshold_iou": 0.5,
        "outcomes": runs,
        "distinct_addresses": len({r["address_id"] for r in results}),
        "geographic_groups": len({r["group"] for r in results}),
        "references": results,
    }


PLACE_CUES = {
    "school": {"elementary_school", "high_school", "public_school", "private_school"},
    "commercial": {"shopping", "corporate_office"},
    "residential": {"apartments"},
    "industrial_storage": {"warehouses", "industrial_company"},
    "healthcare": {"hospital", "childrens_hospital"},
}
UNIT_CUES = {
    "APARTMENT": "residential",
    "FLAT": "residential",
    "COTTAGE": "residential",
    "SHOP": "commercial",
    "KIOSK": "commercial",
    "OFFICE": "commercial",
    "FACTORY": "industrial_storage",
    "WAREHOUSE": "industrial_storage",
}


def site_cues(db, geo):
    """Mapped place points inside a named property can guide sampling. Reviewers establish actual building use."""
    by_category = {
        category: cue for cue, categories in PLACE_CUES.items() for category in categories
    }
    points, categories = [], []
    for lon, lat, category in geo.execute(
        "SELECT lon,lat,category FROM places WHERE category IN (SELECT value FROM json_each(?))",
        (json.dumps(list(by_category)),),
    ):
        if lon is not None and lat is not None:
            points.append(Point(lon, lat))
            categories.append(by_category[category])
    tree = STRtree(points)
    by_surface = {}
    by_title = {}
    for title, surface, geometry in db.execute("""SELECT DISTINCT p.id,p.surface,s.geometry
            FROM record r JOIN json_each(r.property_ids) j JOIN property p ON p.id=j.value JOIN surface s ON s.id=p.surface"""):
        if surface not in by_surface:
            by_surface[surface] = {
                categories[int(i)]
                for i in tree.query(shape(json.loads(geometry)), predicate="covers")
            }
        by_title[title] = by_surface[surface]
    return by_title


def review_sites(db, root, output, references, limit=120):
    with closing(
        sqlite3.connect(f"file:{root / 'data/australia_geo.db'}?mode=ro", uri=True)
    ) as geo:
        names = {
            r[0]: r[1:] for r in geo.execute("SELECT id,postcode,street,number,unit FROM addresses")
        }
        cues_by_title = site_cues(db, geo)
    previous_ids = {r["address_id"] for r in references}
    previous_groups = {r["group"] for r in references}
    cells = defaultdict(lambda: defaultdict(list))
    for aid, uuid, state, suburb, lat, lon, status, cnt, pids in db.execute(
        "SELECT address_id,uuid,state,suburb,lat,lon,status,pin_count,property_ids FROM record"
    ):
        x, y = lonlat_to_tile_xy(lon, lat, 17)
        if aid in previous_ids or f"z17:{int(x)}:{int(y)}" in previous_groups:
            continue
        titles = tuple(json.loads(pids))
        cues = set().union(*(cues_by_title.get(t, set()) for t in titles))
        unit = (names[aid][-1] or "").partition(" ")[0]
        if unit in UNIT_CUES:
            cues.add(UNIT_CUES[unit])
        cue = "+".join(sorted(cues)) if cues else "unknown"
        bucket = "mixed" if len(cues) > 1 else cue
        order = hashlib.sha256(f"property-review-1/{uuid}".encode()).hexdigest()
        cells[bucket][(state, suburb, status)].append((order, aid, uuid, lat, lon, cnt, titles, cue))
    # Alternate between use cues, and within each cue rotate through localities and mapping outcomes.
    rotation = {bucket: deque(sorted(groups)) for bucket, groups in sorted(cells.items())}
    for groups in cells.values():
        for values in groups.values():
            values.sort(reverse=True)
    seen_pins, seen_sites, seen_properties = set(), set(), set()
    selected = []
    while len(selected) < limit and rotation:
        for bucket, groups in list(rotation.items()):
            key = groups.popleft()
            items = cells[bucket][key]
            while items:
                _, aid, uuid, lat, lon, ct, titles, cue = items.pop()
                site = (*key[:2], *names[aid][:-1])
                ids = set(titles)
                if (lon, lat) in seen_pins or site in seen_sites or ids & seen_properties:
                    continue
                seen_pins.add((lon, lat))
                seen_sites.add(site)
                seen_properties.update(ids)
                link = "/?" + urlencode({"address": aid, "addressUuid": uuid})
                selected.append((aid, uuid, *key, ct, " ".join(sorted(ids)), cue, link))
                break
            if items:
                groups.append(key)
            if not groups:
                del rotation[bucket]
            if len(selected) == limit:
                break
    with output.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            (
                "address_id",
                "address_uuid",
                "state",
                "locality",
                "mapping_status",
                "addresses_at_pin",
                "official_property_ids",
                "sampling_context_only",
                "addr_review_path",
            )
        )
        w.writerows(selected)
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--register", type=Path)
    p.add_argument(
        "--previous-statuses",
        type=Path,
        help="compare status counts with a saved run on the same address IDs",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--example-map", action="store_true", help="draw the Cambridge and Docklands examples"
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with closing(
        sqlite3.connect(f"file:{args.register or args.root / DEST}?mode=ro", uri=True)
    ) as db:
        report = compare(db, args.root)
        if args.previous_statuses:
            before = json.loads(args.previous_statuses.read_text())
            after = {str(k): v for k, v in db.execute("SELECT address_id,status FROM record")}
            if before.keys() != after.keys():
                raise ValueError(
                    "The two runs have different address IDs. Compare them on the same address register."
                )
            previous = Counter(before.values())
            current = Counter(after.values())
            report["attribution_comparison"] = {
                "addresses": len(after),
                "earlier_status_counts": dict(sorted(previous.items())),
                "current_status_counts": dict(sorted(current.items())),
                "one_building_candidate_change": current["one_building_candidate"]
                - previous["one_building_candidate"],
            }
        selected = review_sites(
            db, args.root, args.out / "fieldwork-review-sites.csv", report["references"]
        )
        report["review_sites"] = len(selected)
        report["review_site_cues"] = dict(Counter(row[-2] for row in selected))
        (args.out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
        if args.example_map:
            from .property_register_figure import draw_examples

            draw_examples(db, args.root, args.out / "property-mapping-comparison.png")
    print(json.dumps({k: v for k, v in report.items() if k != "references"}))


if __name__ == "__main__":
    main()
