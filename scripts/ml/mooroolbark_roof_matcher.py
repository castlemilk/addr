"""Match source-bound roof masks to active Mooroolbark address properties for review."""

import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from shapely import STRtree
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

from . import fieldwork_review as fw
from .commercial_outline_corrections import to_geo
from .mooroolbark_fieldwork import pixel_parts
from .mooroolbark_register import BASE
from .mooroolbark_roof_inference import POLICY
from .mooroolbark_support import overlap
from .scene_batch import signature
from .scene_training import atomic_json
from .segmentation import iter_polygons

VERSION = "residential-roof-matcher-v1"
# These are candidate filters. Confidence and accuracy come from independent review.
MIN_ROOF_M2 = 20
MIN_LOT_SHARE = 0.85
PROMPT_IOU = 0.65
MAP_IOU = 0.50
AERIAL_RESULTS = {"both_sources", "aerial_only", "disagree"}
NON_DWELLING = {"common_access", "registered_reserve", "road", "group_property"}


def read(path):
    return json.loads(path.read_bytes())


def by_field(features, field):
    result = defaultdict(list)
    for feature in features:
        result[int(feature["properties"][field])].append(feature)
    return result


def lot_use(properties):
    designation = properties["parcel_spi"].upper().split(chr(92), 1)[0]
    if designation == "RES" or (designation.startswith("RES") and designation[3:].isdigit()):
        return "registered_reserve"
    if any(
        designation.startswith(prefix)
        and (not designation[len(prefix) :] or designation[len(prefix) :].isdigit())
        for prefix in ("CM", "CP")
    ):
        return "common_access"
    if properties.get("parcel_road") == "Y":
        return "road"
    if properties.get("parcel_accessory_lot") == "Y":
        return "accessory"
    return "lot"


class Cadastre:
    def __init__(self, snapshot, active_properties):
        self.properties = by_field(
            snapshot["properties"] + snapshot.get("contextProperties", []), "prop_pfi"
        )
        self.parcels = by_field(snapshot["parcels"], "parcel_pfi")
        self.links, self.reverse = defaultdict(set), defaultdict(set)
        for pid, lot in snapshot["links"]:
            self.links[pid].add(lot)
            self.reverse[lot].add(pid)
        self.active = active_properties
        self.open_space = [shape(f["geometry"]) for f in snapshot.get("openSpace", [])]
        self.open_space_index = STRtree(self.open_space)

    def site(self, pid):
        addresses = self.active.get(pid, set())
        surfaces = self.properties.get(pid, [])
        lot_ids = self.links.get(pid, set())
        lots = [
            f
            for lot in sorted(lot_ids)
            for f in self.parcels.get(lot, [])
            if f["properties"]["parcel_status"] in ("A", None)
        ]
        lots_seen = {int(f["properties"]["parcel_pfi"]) for f in lots}
        spis = sorted({f["properties"]["parcel_spi"] for f in lots})
        parcel_kinds = {lot_use(f["properties"]) for f in lots}
        if not surfaces or not lot_ids or lot_ids != lots_seen or not addresses:
            return "parcel_unresolved", None, spis
        if any(f["properties"]["parv_z_level"] != "G" for f in lots) or any(
            f["properties"]["propv_z_level"] != "G" for f in surfaces
        ):
            return "parcel_unresolved", None, spis
        lot_polys = [shape(f["geometry"]) for f in lots]
        property_polys = [shape(f["geometry"]) for f in surfaces]
        if any(not g.is_valid or g.is_empty for g in lot_polys + property_polys):
            return "parcel_unresolved", None, spis
        address_land = unary_union(property_polys)
        if len(parcel_kinds) == 1 and next(iter(parcel_kinds)) in NON_DWELLING:
            union = unary_union(lot_polys)
            if union.intersection(address_land).area < 0.9 * address_land.area:
                return "parcel_unresolved", None, spis
            return next(iter(parcel_kinds)), None, spis
        if any(f["properties"]["prop_property_type"] == "G" for f in surfaces):
            return "group_property", None, spis
        park_ids = self.open_space_index.query(address_land, predicate="intersects")
        if len(park_ids):
            parks = unary_union([self.open_space[i] for i in park_ids])
            if address_land.intersection(parks).area >= 0.85 * address_land.area:
                return "public_open_space_check", None, spis
        primary = [f for f in lots if lot_use(f["properties"]) == "lot"]
        main_ids = {int(f["properties"]["parcel_pfi"]) for f in primary}
        if len(main_ids) != 1:
            return "multiple_lots" if main_ids else "parcel_unresolved", None, spis
        main_id = next(iter(main_ids))
        ground = unary_union([shape(f["geometry"]) for f in primary])
        permitted = ground.intersection(address_land)
        if permitted.is_empty or permitted.area < 0.85 * ground.area:
            return "parcel_unresolved", None, spis
        competing = {
            q
            for q in self.reverse[main_id] - {pid}
            if self.active.get(q)
            and not (
                self.properties.get(q)
                and all(f["properties"]["prop_property_type"] == "G" for f in self.properties[q])
            )
        }
        if len(addresses) != 1 or competing:
            return "shared_address_identity", permitted, spis
        return "individual_lot", permitted, spis


@dataclass
class Mask:
    geometry: object
    score: float
    prompt: str
    key: str
    cut: bool = False


class Tile:
    """Spatial index over source-pixel mask geometry, shared by every address in the source tile."""

    def __init__(self, rows, model):
        self.masks = [
            Mask(shape(z["geometry"]), z["score"], z["prompt"], z["id"], z["cut"]) for z in rows
        ]
        self.index = STRtree([m.geometry for m in self.masks])
        self.model = model
        self.bounds = box(0, 0, model["image_width"], model["image_height"])

    def nearby(self, land):
        return [self.masks[i] for i in self.index.query(land, predicate="intersects")]


def best_iou(geometry, others):
    return max((overlap(geometry, other) for other in others), default=0.0)


def choose(land, masks, mapped, old, metres_per_pixel):
    """Require an address-contained dwelling and corroboration. Competing dwelling-sized roofs defer to review."""
    valid = [
        m
        for m in masks
        if not m.cut
        and m.geometry.is_valid
        and m.geometry.area * metres_per_pixel**2 >= MIN_ROOF_M2
    ]
    inside = [(m, m.geometry.intersection(land).area / m.geometry.area) for m in valid]
    houses = [
        (m, share)
        for m, share in inside
        if m.prompt == "house" and share >= MIN_LOT_SHARE and m.score >= 0.60
    ]
    roof_masks = [m.geometry for m in valid if m.prompt == "building roof" and m.score >= 0.55]
    ranked = []
    for m, share in houses:
        geo = m.geometry
        votes = {
            "prompt_agreement": best_iou(geo, roof_masks),
            "map_agreement": best_iou(geo, mapped),
            "legacy_mask_agreement": best_iou(geo, old),
            "lot_share": share,
            "house_score": m.score,
            "area_m2": geo.area * metres_per_pixel**2,
        }
        if votes["prompt_agreement"] >= PROMPT_IOU or votes["map_agreement"] >= MAP_IOU:
            rank = (
                votes["map_agreement"] >= MAP_IOU,
                votes["prompt_agreement"],
                votes["map_agreement"],
                m.score,
                m.key,
            )
            ranked.append((rank, m, votes))
    if not ranked:
        crossing = any(0.15 <= share < MIN_LOT_SHARE and m.score >= 0.6 for m, share in inside)
        return ("crosses_lot" if crossing else "no_supported_mask"), None, {}
    _, winner, votes = max(ranked, key=lambda v: v[0])
    for other, _ in houses:
        if other.key == winner.key or overlap(winner.geometry, other.geometry) >= PROMPT_IOU:
            continue
        if (
            other.geometry.area >= 0.25 * winner.geometry.area
            and best_iou(other.geometry, roof_masks) >= PROMPT_IOU
        ):
            return "competing_roofs", None, votes
    return "corroborated_draft", winner, votes


def source_model(root, row):
    folder = root / "data/scenes" / row["original_scene"]
    path = folder / "models" / (row["model_signature"] + ".json")
    model = read(path if path.exists() else folder / "latest.json")
    if (model["model_signature"], model["image_sha256"]) != (
        row["model_signature"],
        row["original_sha256"],
    ):
        raise ValueError("Stale image or coordinate frame for " + row["original_scene"])
    return model


def px_geometry(geo, model):
    return unary_union(
        [pixel for surface in iter_polygons(geo) for pixel in pixel_parts(surface, model)]
    )


def match_site(row, site, tile, mapped, old, prior, metres_per_pixel):
    relation, world, spis = site
    result = {
        "address_pfi": int(row["address_pfi"]),
        "property": row["property_id"],
        "address": row["address"],
        "scene": row["original_scene"],
        "photo": row["original_sha256"],
        "baseline": row["engine_result"],
        "baseline_aerial": row["existing_aerial_id"] if prior is not None else None,
        "relation": relation,
        "lots": spis,
        "decision": relation,
        "physical_roof_id": None,
        "geometry": None,
        "source": None,
        "evidence": {},
        "trainingEligible": False,
        "review_role": row["review_role"],
    }
    if relation != "individual_lot":
        return result
    land = px_geometry(world, tile.model)
    if not tile.bounds.buffer(0.01).covers(land):
        result["decision"] = "incomplete_image"
        return result
    if row["engine_result"] == "both_sources" and prior is not None:
        if (
            tile.bounds.buffer(0.01).covers(prior)
            and prior.intersection(land).area / prior.area >= MIN_LOT_SHARE
        ):
            result.update(
                decision="retain_two_source",
                physical_roof_id=row["existing_aerial_id"],
                geometry=mapping(to_geo(prior, tile.model)),
                source="earlier_engine",
            )
            return result
    decision, chosen, evidence = choose(land, tile.nearby(land), mapped, old, metres_per_pixel)
    result.update(decision=decision, evidence=evidence)
    if chosen:
        result.update(
            physical_roof_id=row["original_sha256"] + "/" + chosen.key,
            geometry=mapping(to_geo(chosen.geometry, tile.model)),
            source="two_prompt_sam3",
        )
    return result


def resolve_shared(results):
    """Do not assign the same physical roof twice, including in adjoining source images."""
    assigned = [r for r in results if r["geometry"] is not None]
    shapes = [shape(r["geometry"]) for r in assigned]
    tree = STRtree(shapes)
    conflicts = defaultdict(set)
    for i, geom in enumerate(shapes):
        for j in tree.query(geom, predicate="intersects"):
            if j <= i:
                continue
            a, b = assigned[i], assigned[j]
            if (
                a["physical_roof_id"] == b["physical_roof_id"]
                or overlap(geom, shapes[j]) >= PROMPT_IOU
            ):
                conflicts[i].add(b["address_pfi"])
                conflicts[j].add(a["address_pfi"])
    for i, other in conflicts.items():
        candidate = assigned[i]
        candidate.update(
            decision="shared_physical",
            source=None,
            geometry=None,
            physical_roof_id=None,
            shared_candidate_id=candidate["physical_roof_id"],
            overlapping_address_pfis=sorted(other),
        )


def run(queue, snapshots, cache, output, *, root=Path("."), batch=None):
    cad = read(snapshots)
    if cad["queueSha256"] != fw.sha_file(queue):
        raise ValueError("Cadastre was captured for a different queue")
    with queue.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len({r["address_pfi"] for r in rows}) != len(rows):
        raise ValueError("Duplicate address ID in queue")
    wanted = {int(r["address_pfi"]) for r in rows if batch is None or int(r["batch"]) == batch}
    if not wanted:
        raise ValueError("Empty pilot batch")
    index = cache / "index.json"
    if not index.exists() and batch is not None:
        index = cache / f"index-batch-{batch}.json"
        rows = [r for r in rows if int(r["address_pfi"]) in wanted]
    source_cache = read(index)
    tiles, results = {}, []
    with closing(
        sqlite3.connect((root / BASE / "current.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.row_factory = sqlite3.Row
        active = defaultdict(set)
        for g, pfi in db.execute(
            "SELECT government_property,pfi FROM coverage WHERE active AND numbered AND government_property LIKE 'VIC:%'"
        ):
            active[int(g[4:])].add(pfi)
        authority = Cadastre(cad, active)
        for row in rows:
            pfi, pid = int(row["address_pfi"]), int(row["property_id"].removeprefix("VIC:"))
            baseline = db.execute(
                "SELECT * FROM coverage WHERE pfi=? AND active AND numbered", (pfi,)
            ).fetchone()
            if not baseline or (
                baseline["government_property"],
                baseline["address_result"],
                baseline["scene"],
                baseline["aerial_id"] or "",
                baseline["mapped_id"] or "",
            ) != (
                row["property_id"],
                row["engine_result"],
                row["original_scene"],
                row["existing_aerial_id"],
                row["existing_mapped_id"],
            ):
                raise ValueError(f"Register has changed for {pfi}")
            sid, digest = row["original_scene"], row["original_sha256"]
            key = (sid, digest, row["model_signature"])
            if key not in tiles:
                ref = source_cache[digest]
                path = cache / ref["file"]
                if fw.sha_file(path) != ref["checksum"]:
                    raise ValueError(f"Changed prediction cache: {sid}")
                saved = read(path)
                if (
                    saved["inputs"]["photo"] != digest
                    or saved["inputs"]["policy"] != POLICY
                    or saved["prediction_sha256"] != signature(saved["structures"])
                ):
                    raise ValueError(f"Unbound roof masks for {sid}")
                model = source_model(root, row)
                if saved["size"] != [model["image_width"], model["image_height"]]:
                    raise ValueError(f"Wrong mask frame: {sid}")
                (resolution,) = db.execute(
                    "SELECT resolution FROM imagery WHERE scene=?", (sid,)
                ).fetchone()
                tiles[key] = Tile(saved["structures"], model), resolution
            tile, gsd = tiles[key]
            site = authority.site(pid)
            mapped, old, prior = [], [], None
            prior_world = None
            if site[0] == "individual_lot":
                for z in db.execute(
                    "SELECT f.geometry FROM intersection i JOIN footprint f ON f.id=i.footprint WHERE i.surface=? AND i.share>=.5",
                    (baseline["surface"],),
                ):
                    mapped.append(px_geometry(shape(json.loads(z[0])), tile.model))
                for oid, geom in db.execute(
                    "SELECT a.id,a.geometry FROM aerial_site s JOIN aerial a ON a.id=s.roof WHERE s.surface=? AND a.complete",
                    (baseline["surface"],),
                ):
                    g = px_geometry(shape(json.loads(geom)), tile.model)
                    old.append(g)
                    if oid == row["existing_aerial_id"] and row["engine_result"] in AERIAL_RESULTS:
                        prior = g
                        prior_world = json.loads(geom)
            result = match_site(row, site, tile, mapped, old, prior, gsd)
            if result["decision"] == "retain_two_source":
                result["geometry"] = prior_world
            result["baseline_aerial"] = (
                row["existing_aerial_id"]
                if row["engine_result"] in AERIAL_RESULTS and row["existing_aerial_id"]
                else None
            )
            results.append(result)
    resolve_shared(results)
    results = [r for r in results if r["address_pfi"] in wanted]
    record = {
        "version": VERSION,
        "queue_sha256": fw.sha_file(queue),
        "cadastre_sha256": fw.sha_file(snapshots),
        "predictions_index_sha256": fw.sha_file(index),
        "results": results,
    }
    atomic_json(output, record)
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--queue", type=Path, required=True)
    cli.add_argument("--cadastre", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--batch", type=int)
    args = cli.parse_args()
    run(args.queue, args.cadastre, args.cache, args.out, batch=args.batch)
