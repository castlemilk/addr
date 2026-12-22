"""Measure suburb coverage, replay both roof comparisons, and stage the next Mooroolbark reviews."""

import argparse
import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict, deque
from contextlib import closing
from pathlib import Path

from shapely import STRtree
from shapely.geometry import Polygon, shape

from scripts.ml.mooroolbark_register import BASE, BOUNDARY
from scripts.ml.mooroolbark_support import overlap
from scripts.ml.property_register import DEST
from scripts.ml.tiles import iter_tiles, lonlat_to_tile_xy

from .property_register_benchmark import compare, site_cues

METRICS = """count(*) AS addresses, count(surface) AS linked_property, sum(coalesce(mapped,0)) AS mapped_building,
    sum(coalesce(photographed,0)) AS aerial_roof, sum(roof_evidence) AS any_roof, sum(partial_cover) AS parcel_portion_only,
    sum(coalesce(frame_coverage=1,0)) AS full_roof_scan, sum(coalesce(canopy_coverage=1,0)) AS full_tree_scan,
    sum(coalesce(address_result='both_sources',0)) AS supported_by_both,
    sum(coalesce(address_result IN ('both_sources','mapped_only','aerial_only'),0)) AS single_candidate"""


def statistics(db):
    out = {}
    for name, where in (
        ("all_records", "1"),
        ("active_numbered", "active AND numbered"),
        ("active_unnumbered", "active AND NOT numbered"),
        ("proposed", "NOT active"),
    ):
        out[name] = dict(db.execute(f"SELECT {METRICS} FROM coverage WHERE {where}").fetchone())
    out["active_numbered_outcomes"] = dict(
        db.execute(
            "SELECT address_result,count(*) FROM coverage WHERE active AND numbered GROUP BY address_result"
        )
    )
    out["original_address_links"] = dict(
        db.execute("SELECT reason,count(*) FROM local_link GROUP BY reason")
    )
    out["district_support"] = dict(
        db.execute("""SELECT count(DISTINCT government_property) distinct_property_ids,
        sum(one_frame_coverage=1) whole_property_in_one_image,
        sum(EXISTS(SELECT 1 FROM shared_roof h WHERE h.surface=c.surface AND h.relation='numbered_units')) shared_unit_roof,
        sum(EXISTS(SELECT 1 FROM shared_roof h WHERE h.surface=c.surface AND h.relation='commercial_row')) shared_commercial_roof,
        sum(address_result='both_sources' AND EXISTS(SELECT 1 FROM site_graph g WHERE g.surface=c.surface)) linked_roof_graph
        FROM coverage c WHERE active AND numbered""").fetchone()
    )
    out["sources"] = [
        dict(r) for r in db.execute("SELECT id,provider,date,url,sha256 FROM source ORDER BY id")
    ]
    out["zoning"] = [
        dict(r)
        for r in db.execute("""SELECT zone_context,count(*) addresses,
        sum(roof_evidence) site_roof,sum(partial_cover) portion_only,sum(address_result='both_sources') agreement
        FROM coverage WHERE active AND numbered GROUP BY zone_context ORDER BY addresses DESC""")
    ]
    out["completed_scans"] = dict(
        db.execute("SELECT kind,count(*) FROM completed_scan GROUP BY kind")
    )
    out["education_properties"] = [
        dict(r)
        for r in db.execute("""SELECT c.pfi,c.title,count(b.mapped) matched_buildings
      FROM coverage c LEFT JOIN site_building b ON b.surface=c.surface WHERE c.zone_context='education' AND c.active AND c.numbered
      GROUP BY c.pfi ORDER BY c.pfi""")
    ]
    return out


def commercial_proposals(db, output):
    features = []
    for r in db.execute("""SELECT c.pfi,c.title,c.government_property,h.*,i.image_sha,i.signature FROM coverage c
        JOIN roof_cover h ON h.surface=c.surface JOIN imagery i ON i.scene=h.scene WHERE c.active AND c.numbered AND c.cover_proposal ORDER BY c.pfi"""):
        features.append(
            {
                "type": "Feature",
                "id": r["pfi"],
                "geometry": json.loads(r["geometry"]),
                "properties": {
                    "address": r["title"],
                    "vicmap_property": r["government_property"],
                    "scope": "roof-covered portion of the property",
                    "review_status": "awaiting human review",
                    "training_eligible": False,
                    "mapped_buildings": json.loads(r["mapped_ids"]),
                    "model_observations": json.loads(r["aerial_ids"]),
                    "scene": r["scene"],
                    "image_sha256": r["image_sha"],
                    "model_signature": r["signature"],
                    "minimum_model_score": r["minimum_score"],
                    "on_property_iou": r["agreement"],
                    "fraction_of_property": r["lot_share"],
                    "local_review_link": f"/mooroolbark?pfi={r['pfi']}",
                },
            }
        )
    output.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, separators=(",", ":"))
        + "\n"
    )
    return len(features)


def addressed(db, baseline, root):
    before = compare(baseline, root)
    refs = sqlite3.connect(f"file:{root / 'data/reviews/eyes/eyes.sqlite'}?mode=ro", uri=True)
    rows = []
    try:
        for case in before["references"]:
            original = baseline.execute(
                "SELECT uuid,suburb FROM record WHERE address_id=?", (case["address_id"],)
            ).fetchone()
            if original["suburb"] != "MOOROOLBARK":
                continue
            c = db.execute(
                "SELECT c.* FROM local_link l JOIN coverage c ON c.pfi=l.pfi WHERE l.local_uuid=?",
                (original["uuid"],),
            ).fetchone()
            ref = shape(
                json.loads(
                    refs.execute(
                        'SELECT payload FROM "references" WHERE ref_id=?', (case["reference_id"],)
                    ).fetchone()[0]
                )["geometry_wgs84"]
            )
            outcome = c["address_result"] if c else "no_crosswalk"
            value = None
            if outcome in ("both_sources", "aerial_only"):
                raw = db.execute(
                    "SELECT geometry FROM aerial WHERE id=?", (c["aerial_id"],)
                ).fetchone()[0]
                value = overlap(ref, shape(json.loads(raw)))
            elif outcome == "mapped_only":
                raw = db.execute(
                    "SELECT geometry FROM footprint WHERE id=?", (c["mapped_id"],)
                ).fetchone()[0]
                value = overlap(ref, shape(json.loads(raw)))
            result = (
                "unresolved" if value is None else "match" if value >= 0.5 else "different_outline"
            )
            rows.append(
                {
                    "reference": case["reference_id"],
                    "local_id": case["address_id"],
                    "group": case["group"],
                    "pfi": c["pfi"] if c else None,
                    "before": case["named_property"],
                    "after": {"result": result, "iou": None if value is None else round(value, 4)},
                    "reason": outcome,
                }
            )
    finally:
        refs.close()
    return {
        **{k: dict(Counter(r[k]["result"] for r in rows)) for k in ("before", "after")},
        "distinct_addresses": len({r["local_id"] for r in rows}),
        "groups": len({r["group"] for r in rows}),
        "rows": rows,
    }


def shapes_available(db, root):
    district = shape(json.loads((root / BOUNDARY).read_text())["features"][0]["geometry"])
    ms = [shape(json.loads(r[0])) for r in db.execute("SELECT geometry FROM footprint")]
    with closing(
        sqlite3.connect(f"file:{root / 'data/reviews/eyes/eyes.sqlite'}?mode=ro", uri=True)
    ) as refs:
        rows = refs.execute(
            "SELECT ref_id,scene_id,spatial_group,payload FROM \"references\" WHERE tier IN ('T1','T2')"
        ).fetchall()
    obs = [
        (scene, sha, shape(json.loads(g)))
        for scene, sha, g in db.execute("""SELECT a.scene,i.image_sha,a.geometry FROM aerial a JOIN imagery i ON a.scene=i.scene
         WHERE complete=1 AND score>=.65""")
    ]
    mt, at = STRtree(ms), STRtree([s[2] for s in obs])
    results = []
    for rid, sid, group, raw in rows:
        r = json.loads(raw)
        if r.get("object_kind") != "building" or not r.get("geometry_wgs84"):
            continue
        ref = shape(r["geometry_wgs84"])
        if not ref.is_valid or ref.area == 0 or not district.covers(ref.centroid):
            continue
        blocked_scenes = {sid, *r.get("drawn_over_scene_ids", [])}
        blocked_shas = {r.get("image_sha256"), r.get("boundary_image_sha256")}
        for name in blocked_scenes:
            if not name:
                continue
            a = db.execute("SELECT image_sha FROM imagery WHERE scene=?", (name,)).fetchone()
            if a:
                blocked_shas.add(a[0])
        mapped = max(
            (overlap(ref, ms[int(i)]) for i in mt.query(ref, predicate="intersects")), default=0
        )
        aerial = max(
            (
                overlap(ref, g)
                for i in at.query(ref, predicate="intersects")
                for scene, sha, g in [obs[int(i)]]
                if scene not in blocked_scenes and sha not in blocked_shas
            ),
            default=0,
        )
        results.append(
            {
                "reference": rid,
                "group": group,
                "mapped": round(mapped, 5),
                "aerial_other_image": round(aerial, 5),
                "either": round(max(mapped, aerial), 5),
            }
        )
    return {
        "references": len(results),
        "groups": len({r["group"] for r in results}),
        "passes_at_half_overlap": {
            k: sum(r[k] >= 0.5 for r in results) for k in ("mapped", "aerial_other_image", "either")
        },
        "rows": results,
    }


def previous_review_areas(db, root, path):
    """Use the human pull to reserve reviewed areas without importing any labels."""
    pull = json.loads(path.read_text())
    origin = "https://fieldwork-annotations.ben-ebsworth.workers.dev"
    project = "mooroolbark-review"
    if (pull.get("origin"), pull.get("projectId"), pull.get("source")) != (
        origin,
        project,
        "human:fieldwork",
    ):
        raise ValueError("Expected a Mooroolbark human Fieldwork export.")
    areas = set()
    matched = 0
    for row in pull["decisions"]:
        provenance = row.get("fieldwork") or {}
        if (
            provenance.get("source") != "human:fieldwork"
            or provenance.get("projectId") != project
            or provenance.get("origin") != origin
        ):
            continue
        frame = db.execute(
            "SELECT corners,image_sha FROM imagery WHERE scene=?", (row.get("sceneId"),)
        ).fetchone()
        if frame is None:
            continue
        # Be conservative about geography even if a previous version of the same scene was reviewed.
        areas.update(
            f"z17:{x}:{y}" for x, y in iter_tiles(Polygon(json.loads(frame[0])).bounds, 17)
        )
        item = row.get("itemId")
        if not item or Path(item).name != item:
            continue
        receipt = root / "data/fieldwork-sync" / project / "review/items" / (item + ".json")
        if receipt.is_file():
            saved = json.loads(receipt.read_text())
            doc = saved.get("document") or {}
            meta = (doc.get("metadata") or {}).get("addr") or {}
            if (
                saved.get("origin"),
                doc.get("projectId"),
                doc.get("id"),
                meta.get("sceneId"),
                (meta.get("crop") or {}).get("sourceImageSha256"),
            ) == (origin, project, item, row["sceneId"], frame[1]):
                matched += 1
    return areas, {
        "cursor": pull["cursor"],
        "pull_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "decisions": len(pull["decisions"]),
        "receipts_matching_current_image": matched,
        "reserved_grid_cells": len(areas),
    }


def worklist(db, cues, blocked_groups, output, seen, limit=120, *, by_use=False, root=Path(".")):
    scope_file = root / "docs/mooroolbark-residential/reviewed-land-use.json"
    land_use = json.loads(scope_file.read_text()) if scope_file.is_file() else []
    outside_dwelling_review = {
        (r["pfi"], r["property"]) for r in land_use if r["dwellingRoofApplicable"] is False
    }
    cells = defaultdict(list)
    for r in db.execute("SELECT * FROM coverage WHERE active AND numbered ORDER BY pfi"):
        # A residential planning zone can contain a park or the common drive of a subdivision.
        if r["zone_context"] == "residential" and (r["pfi"], r["government_property"]) in outside_dwelling_review:
            continue
        x, y = lonlat_to_tile_xy(r["lon"], r["lat"], 17)
        group = f"z17:{int(x)}:{int(y)}"
        if group in blocked_groups:
            continue
        context = set(cues.get(r["government_property"], set()))
        if r["unit"].startswith("FLAT "):
            context.add("residential")
        if r["unit"].startswith("SHOP "):
            context.add("commercial")
        zone = r["zone_context"] or "uncovered"
        if by_use and zone not in {"education", "commercial", "industrial", "residential"}:
            continue
        context = {f"{v}_use_cue" for v in context}
        context.add(f"{zone}_zone")
        if r["unit"].startswith("UNIT "):
            context.add("numbered_unit")
        cue = "+".join(sorted(context))
        rank = hashlib.sha256(f"mooroolbark-coverage-1/{r['pfi']}".encode()).hexdigest()
        cells[(r["address_result"] or "no_property", cue, group, zone)].append((rank, r))
    for v in cells.values():
        v.sort(key=lambda pair: pair[0], reverse=True)
    # Rotate across outcomes and context. Spread each stratum across geographic cells.
    strata = defaultdict(deque)
    for k in sorted(cells, key=lambda k: hashlib.sha256(repr(k).encode()).digest()):
        strata[k[3] if by_use else k[:2]].append(k)
    chosen = []
    seen_sites, seen_roofs, seen_pins, seen_premises = seen
    while strata and len(chosen) < limit:
        for stratum, keys in list(strata.items()):
            k = keys.popleft()
            while cells[k]:
                _, r = cells[k].pop()
                site = r["surface"] if r["surface"] is not None else r["government_property"]
                pin = (r["lat"], r["lon"])
                premise = (r["street"], r["number"])
                roofs = {v for v in (r["mapped_id"], r["aerial_id"]) if v}
                if (
                    site in seen_sites
                    or pin in seen_pins
                    or premise in seen_premises
                    or roofs & seen_roofs
                ):
                    continue
                geometry = db.execute(
                    "SELECT geometry FROM surface WHERE id=?", (r["surface"],)
                ).fetchone()
                if geometry and any(
                    f"z17:{x}:{y}" in blocked_groups
                    for x, y in iter_tiles(shape(json.loads(geometry[0])).bounds, 17)
                ):
                    continue
                roofs.update(
                    v[0]
                    for v in db.execute(
                        """SELECT footprint FROM intersection WHERE surface=? AND share>=.5
                       UNION SELECT roof FROM aerial_site WHERE surface=? UNION SELECT coalesce(mapped,aerial) FROM shared_roof WHERE surface=?
                       UNION SELECT j.value FROM roof_cover h JOIN json_each(h.mapped_ids) j WHERE h.surface=?
                       UNION SELECT j.value FROM roof_cover h JOIN json_each(h.aerial_ids) j WHERE h.surface=?""",
                        (site, site, site, site, site),
                    )
                )
                if roofs & seen_roofs:
                    continue
                seen_sites.add(site)
                seen_pins.add(pin)
                seen_premises.add(premise)
                seen_roofs.update(roofs)
                chosen.append(
                    (
                        r["pfi"],
                        r["title"],
                        k[0],
                        k[1],
                        k[2],
                        r["government_property"],
                        f"/mooroolbark?pfi={r['pfi']}",
                        k[3],
                    )
                )
                break
            if cells[k]:
                keys.append(k)
            if not keys:
                del strata[stratum]
            if len(chosen) == limit:
                break
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "vicmap_address_pfi",
                "address",
                "outcome",
                "sampling_context",
                "spatial_group",
                "government_property",
                "local_review_link",
                "planning_context",
            )
        )
        writer.writerows(chosen)
    return {
        "sites": len(chosen),
        "groups": len({r[4] for r in chosen}),
        "outcomes": dict(Counter(r[2] for r in chosen)),
        "sampling_contexts": dict(Counter(r[3] for r in chosen)),
        "planning_contexts": dict(Counter(r[7] for r in chosen)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fieldwork-decisions", type=Path)
    p.add_argument("--figure", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with (
        closing(
            sqlite3.connect(f"file:{a.root / BASE / 'current.sqlite'}?mode=ro", uri=True)
        ) as db,
        closing(sqlite3.connect(f"file:{a.root / DEST}?mode=ro", uri=True)) as baseline,
        closing(
            sqlite3.connect(f"file:{a.root / 'data/australia_geo.db'}?mode=ro", uri=True)
        ) as geo,
    ):
        db.row_factory = sqlite3.Row
        report = statistics(db)
        report["commercial_review_proposals"] = commercial_proposals(
            db, a.out / "commercial-roof-proposals.geojson"
        )
        report["addressed_roofs"] = addressed(db, baseline, a.root)
        report["outline_retrieval"] = shapes_available(db, a.root)
        blocked = {
            r["group"] for k in ("addressed_roofs", "outline_retrieval") for r in report[k]["rows"]
        }
        reference_groups = blocked.copy()
        seen = (set(), set(), set(), set())
        cues = site_cues(db, geo)
        if a.fieldwork_decisions:
            reviewed, report["previous_fieldwork"] = previous_review_areas(
                db, a.root, a.fieldwork_decisions
            )
            blocked.update(reviewed)
        report["fieldwork_batch"] = worklist(
            db, cues, blocked, a.out / "mooroolbark-review-sites.csv", seen, root=a.root
        )
        report["use_review_batch"] = worklist(
            db,
            cues,
            reference_groups,
            a.out / "mooroolbark-site-uses.csv",
            seen,
            limit=40,
            by_use=True,
            root=a.root,
        )
        if a.figure:
            from .mooroolbark_figure import plot, plot_cambridge

            plot(db, geo, a.out / "mooroolbark-coverage.png")
            plot_cambridge(db, a.root, a.out / "cambridge-roof-comparison.png")
        (a.out / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps(
                {
                    k: (
                        {kk: vv for kk, vv in v.items() if kk != "rows"}
                        if isinstance(v, dict)
                        else v
                    )
                    for k, v in report.items()
                    if k != "sources"
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
