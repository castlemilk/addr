"""Rescan unresolved residential parcels at native photo scale, with whole-scene and lot checks."""

import argparse
import csv
import io
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from PIL import Image
from shapely import STRtree
from shapely.affinity import translate
from shapely.geometry import Point, box, mapping, shape

from . import fieldwork_review as fw
from .commercial_outline_corrections import to_geo
from .fieldwork_feedback import _atomic_bytes
from .mooroolbark_register import BASE
from .mooroolbark_roof_inference import POLICY
from .mooroolbark_roof_inference import run as infer_photos
from .mooroolbark_roof_matcher import (
    MAP_IOU,
    MIN_LOT_SHARE,
    MIN_ROOF_M2,
    PROMPT_IOU,
    Cadastre,
    Mask,
    Tile,
    best_iou,
    px_geometry,
    read,
    source_model,
)
from .mooroolbark_support import overlap
from .scene_batch import signature
from .scene_training import atomic_json, atomic_text
from .training.common import lonlat_to_pixel

VERSION = "residential-native-parcel-rescan-v2"
RETRY = {"no_supported_mask", "crosses_lot", "competing_roofs"}
MIN_COMPETING_DISTANCE_M = 3.0


def input_rows(queue, baseline, cadastre, full_cache):
    old = read(baseline)
    if (
        old["version"] != "residential-roof-matcher-v1"
        or old["queue_sha256"] != fw.sha_file(queue)
        or old["cadastre_sha256"] != fw.sha_file(cadastre)
        or old["predictions_index_sha256"] != fw.sha_file(full_cache / "index.json")
    ):
        raise ValueError("Frozen matcher inputs have changed")
    with queue.open(newline="") as source:
        addresses = list(csv.DictReader(source))
    rows = {r["address_pfi"]: r for r in old["results"]}
    if (
        len(rows) != len(old["results"])
        or len(rows) != len(addresses)
        or set(rows) != {int(r["address_pfi"]) for r in addresses}
    ):
        raise ValueError("Incomplete or duplicate baseline address")
    return old, [(r, rows[int(r["address_pfi"])]) for r in addresses]


def crop_box(row):
    return tuple(int(row["crop_" + k]) for k in ("x", "y", "width", "height"))


def prepare(rows, directory, root=Path(".")):
    """Only original image pixels reach the detector. Keep a digest of every crop and its native offset."""
    photos = directory / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    csv_data = io.StringIO(newline="")
    writer = csv.DictWriter(
        csv_data, fieldnames=["address_pfi", "original_sha256", "original_photo"]
    )
    writer.writeheader()
    frames, sources = {}, {}
    for row, baseline in rows:
        if baseline["decision"] not in RETRY or baseline["relation"] != "individual_lot":
            continue
        if baseline["geometry"] or baseline["photo"] != row["original_sha256"]:
            raise ValueError("Invalid starting candidate or source")
        source = root / row["original_photo"]
        if source not in sources:
            with Image.open(source) as image:
                sources[source] = (fw.sha_file(source), image.size)
        recorded_sha, (width, height) = sources[source]
        if recorded_sha != row["original_sha256"]:
            raise ValueError("Original aerial changed")
        crop = crop_box(row)
        if (
            min(crop[:2]) < 0
            or min(crop[2:]) <= 0
            or crop[0] + crop[2] > width
            or crop[1] + crop[3] > height
        ):
            raise ValueError("Invalid native crop")
        raw = fw.crop_png(source, crop)
        digest = fw.sha256(raw)
        path = photos / (digest + ".png")
        if path.exists():
            if fw.sha_file(path) != digest:
                raise ValueError("Changed native crop")
        else:
            _atomic_bytes(path, raw)
        writer.writerow(
            {
                "address_pfi": row["address_pfi"],
                "original_sha256": digest,
                "original_photo": str(path),
            }
        )
        frames[int(row["address_pfi"])] = {
            "photo": row["original_sha256"],
            "crop": list(crop),
            "crop_sha256": digest,
        }
    atomic_text(directory / "focus-photos.csv", csv_data.getvalue())
    atomic_json(directory / "frames.json", frames)
    return frames


def supported_houses(masks, land, gsd):
    valid = [
        m
        for m in masks
        if not m.cut and m.geometry.is_valid and m.geometry.area * gsd**2 >= MIN_ROOF_M2
    ]
    roofs = [m for m in valid if m.prompt == "building roof" and m.score >= 0.55]
    houses = []
    for m in valid:
        if m.prompt != "house" or m.score < 0.60:
            continue
        share = m.geometry.intersection(land).area / m.geometry.area
        if share < MIN_LOT_SHARE:
            continue
        agreements = [
            (overlap(m.geometry, r.geometry), r.score)
            for r in roofs
            if m.geometry.intersects(r.geometry)
        ]
        iou, score = max(agreements, default=(0.0, 0.0))
        if iou >= PROMPT_IOU:
            houses.append((m, iou, score, share))
    return houses, valid


def select_focus(land, point, focused, full, mapped, gsd):
    """A crop can reveal a hidden roof at a new scale; the lot and original scene still constrain attribution."""
    candidates, _ = supported_houses(focused, land, gsd)
    full_houses, full_valid = supported_houses(full, land, gsd)
    if not candidates:
        return None, {"reason": "no_contained_dual_prompt_roof"}
    whole = [m.geometry for m in full_valid if m.score >= 0.55]
    eligible = []
    vetoes = set()
    for candidate, agreement, roof_score, share in candidates:
        g = candidate.geometry
        scene_iou = best_iou(g, whole)
        map_iou = best_iou(g, mapped)
        witnessed = max(scene_iou, map_iou) >= MAP_IOU
        at_point = g.covers(point)
        strong_local = at_point and agreement >= 0.80 and min(candidate.score, roof_score) >= 0.75
        if not witnessed and not strong_local:
            vetoes.add("insufficient_second_evidence")
            continue
        # A crop may stop at a seam in a continuous roof extending onto an adjoining lot.
        broad = [
            m
            for m in full_valid
            if m.score >= 0.6
            and m.geometry.area >= 1.4 * g.area
            and m.geometry.intersection(land).area < 0.65 * m.geometry.area
            and m.geometry.intersection(g).area >= 0.85 * g.area
        ]
        if any(
            a.prompt != b.prompt and overlap(a.geometry, b.geometry) >= PROMPT_IOU
            for a in broad
            for b in broad
        ):
            vetoes.add("wider_shared_envelope")
            continue
        rivals = [
            other.geometry
            for other, *_ in candidates + full_houses
            if other.geometry.area >= 0.25 * g.area and overlap(g, other.geometry) < PROMPT_IOU
        ]
        if rivals and (
            not witnessed
            or not at_point
            or any(h.distance(point) * gsd < MIN_COMPETING_DISTANCE_M for h in rivals)
        ):
            vetoes.add("competing_dwellings")
            continue
        metrics = {
            "focus_prompt_iou": agreement,
            "full_scene_iou": scene_iou,
            "map_iou": map_iou,
            "lot_share": share,
            "contains_address_point": at_point,
            "other_supported_candidates": len(rivals),
            "house_score": candidate.score,
            "roof_score": roof_score,
        }
        rank = (
            witnessed,
            at_point,
            max(scene_iou, map_iou),
            agreement,
            candidate.score,
            candidate.key,
        )
        eligible.append((rank, candidate, metrics))
    if not eligible:
        return None, {"reason": ";".join(sorted(vetoes))}
    _, chosen, metrics = max(eligible, key=lambda t: t[0])
    return chosen, metrics


def withdraw_collisions(rows):
    """A newly recovered roof cannot displace an established address or be claimed twice."""
    assigned = [r for r in rows if r["geometry"]]
    geos = [shape(r["geometry"]) for r in assigned]
    tree = STRtree(geos)
    conflicts = defaultdict(set)
    for i, r in enumerate(assigned):
        if r["decision"] != "native_focus_draft":
            continue
        for j in tree.query(geos[i], predicate="intersects"):
            if i != j and overlap(geos[i], geos[j]) >= PROMPT_IOU:
                conflicts[i].add(assigned[j]["address_pfi"])
    for i, ids in conflicts.items():
        r = assigned[i]
        r["focus"].update(reason="overlaps_existing_claim", overlapping_address_pfis=sorted(ids))
        r.update(
            geometry=None, source=None, physical_roof_id=None, decision=r["focus"]["prior_decision"]
        )


def cached_prediction(cache, reference, digest, size):
    path = cache / reference["file"]
    if fw.sha_file(path) != reference["checksum"]:
        raise ValueError("Changed mask cache")
    doc = read(path)
    if (
        doc["inputs"]["photo"] != digest
        or doc["inputs"]["policy"] != POLICY
        or doc["size"] != list(size)
        or signature(doc["structures"]) != doc["prediction_sha256"]
    ):
        raise ValueError("Mask cache is bound to a different photo, grid or detector")
    return doc


def load_tile(row, root, full_index, full_cache, db, tiles):
    sid, photo = row["original_scene"], row["original_sha256"]
    if (sid, photo) not in tiles:
        model = source_model(root, row)
        full = cached_prediction(
            full_cache, full_index[photo], photo, [model["image_width"], model["image_height"]]
        )
        (gsd,) = db.execute("SELECT resolution FROM imagery WHERE scene=?", (sid,)).fetchone()
        tiles[sid, photo] = Tile(full["structures"], model), full["inputs"]["weights"], gsd
    return tiles[sid, photo]


def larger_nearer_roof(selected, land, point, masks, mapped, gsd):
    """Flag a possible outbuilding assignment without replacing it by a different roof."""
    selected_distance = selected.distance(point) * gsd
    agreement = best_iou(selected, mapped)
    if selected_distance < 10 or agreement >= MAP_IOU:
        return None
    candidates = [
        m
        for m in masks
        if not m.cut
        and m.geometry.is_valid
        and m.score >= POLICY["threshold"]
        and m.geometry.area >= 1.5 * selected.area
        and m.geometry.intersection(land).area >= MIN_LOT_SHARE * m.geometry.area
        and overlap(selected, m.geometry) < 0.25
        and m.geometry.distance(point) * gsd <= selected_distance - 5
    ]
    roofs = [m.geometry for m in candidates if m.prompt == "building roof"]
    options = []
    for m in candidates:
        if m.prompt != "house":
            continue
        peer = best_iou(m.geometry, roofs)
        if peer >= PROMPT_IOU:
            options.append((peer, -m.geometry.distance(point), m.key, m))
    if not options:
        return None
    peer, _, _, m = max(options, key=lambda o: o[:3])
    return m, {
        "selected_distance_m": selected_distance,
        "alternative_distance_m": m.geometry.distance(point) * gsd,
        "alternative_area_ratio": m.geometry.area / selected.area,
        "alternative_prompt_iou": peer,
        "selected_map_iou": agreement,
    }


def screen_assignments(rows, land_register, db, root, full_cache, full_index, tiles):
    records = []
    evaluated = 0
    for row, r in rows:
        if r["relation"] != "individual_lot" or not r["geometry"]:
            continue
        evaluated += 1
        tile, _, gsd = load_tile(row, root, full_index, full_cache, db, tiles)
        surface, lon, lat, prop = db.execute(
            "SELECT surface,lon,lat,government_property FROM coverage WHERE pfi=? AND active AND numbered",
            (r["address_pfi"],),
        ).fetchone()
        if prop != row["property_id"]:
            raise ValueError("Different property during competitor screening")
        relation, world, _ = land_register.site(int(prop[4:]))
        if relation != "individual_lot":
            raise ValueError("Ordinary lot changed during competitor screening")
        land = px_geometry(world, tile.model)
        point = Point(lonlat_to_pixel([(lon, lat)], tile.model)[0])
        maps = [
            px_geometry(shape(json.loads(z[0])), tile.model)
            for z in db.execute(
                "SELECT f.geometry FROM intersection i JOIN footprint f ON f.id=i.footprint WHERE i.surface=? AND i.share>=.5",
                (surface,),
            )
        ]
        choice = larger_nearer_roof(
            px_geometry(shape(r["geometry"]), tile.model), land, point, tile.nearby(land), maps, gsd
        )
        if choice:
            alt, evidence = choice
            records.append(
                {
                    "address_pfi": r["address_pfi"],
                    "address": r["address"],
                    "alternative_id": alt.key,
                    "scene": r["scene"],
                    "photo": r["photo"],
                    "alternative_geometry": mapping(to_geo(alt.geometry, tile.model)),
                    "reason": "larger_roof_nearer_address",
                    "evidence": evidence,
                }
            )
    return {
        "scope": "review priority only",
        "version": "competing-main-roof-screen-v1",
        "evaluated": evaluated,
        "flags": records,
    }


def run(
    queue,
    baseline,
    cadastre,
    full_cache,
    directory,
    models,
    output,
    root=Path("."),
    checks_path=None,
):
    old, rows = input_rows(queue, baseline, cadastre, full_cache)
    frames = prepare(rows, directory, root)
    focus_cache = directory / "masks"
    focus_index = (
        infer_photos(directory / "focus-photos.csv", focus_cache, models) if frames else {}
    )
    full_index = read(full_cache / "index.json")
    tiles = {}
    with closing(
        sqlite3.connect((root / BASE / "current.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        active = defaultdict(set)
        for prop, pfi in db.execute(
            "SELECT government_property,pfi FROM coverage WHERE active AND numbered AND government_property LIKE 'VIC:%'"
        ):
            active[int(prop[4:])].add(pfi)
        land_register = Cadastre(read(cadastre), active)
        for row, result in rows:
            pfi = result["address_pfi"]
            if pfi not in frames:
                continue
            frame = frames[pfi]
            x, y, w, h = frame["crop"]
            tile, full_weights, gsd = load_tile(row, root, full_index, full_cache, db, tiles)
            pd = frame["crop_sha256"]
            doc = cached_prediction(focus_cache, focus_index[pd], pd, (w, h))
            if doc["inputs"]["weights"] != full_weights:
                raise ValueError("Incompatible weights between photo scales")
            surface, lon, lat, prop = db.execute(
                "SELECT surface,lon,lat,government_property FROM coverage WHERE pfi=? AND active AND numbered",
                (pfi,),
            ).fetchone()
            if prop != row["property_id"]:
                raise ValueError("Different address property")
            relation, world, _ = land_register.site(int(prop[4:]))
            if relation != result["relation"] or relation != "individual_lot":
                raise ValueError("Changed address attribution")
            land = px_geometry(world, tile.model)
            result["focus"] = {**frame, "prior_decision": result["decision"]}
            if not box(x, y, x + w, y + h).buffer(0.01).covers(land):
                result["focus"]["reason"] = "incomplete_ground_lot"
                continue
            point = Point(lonlat_to_pixel([(lon, lat)], tile.model)[0])
            footprint_rows = db.execute(
                "SELECT f.geometry FROM intersection i JOIN footprint f ON f.id=i.footprint WHERE i.surface=? AND i.share>=.5",
                (surface,),
            )
            maps = [px_geometry(shape(json.loads(z[0])), tile.model) for z in footprint_rows]
            masks = [
                Mask(
                    translate(shape(z["geometry"]), x, y),
                    z["score"],
                    z["prompt"],
                    z["id"],
                    z["cut"],
                )
                for z in doc["structures"]
            ]
            chosen, evidence = select_focus(land, point, masks, tile.nearby(land), maps, gsd)
            result["focus"].update(evidence)
            if chosen:
                result.update(
                    decision="native_focus_draft",
                    source="native_parcel_sam3",
                    physical_roof_id=pd + "/" + chosen.key,
                    geometry=mapping(to_geo(chosen.geometry, tile.model)),
                )
        withdraw_collisions(old["results"])
        checks = (
            screen_assignments(rows, land_register, db, root, full_cache, full_index, tiles)
            if checks_path
            else None
        )
    result = {
        **old,
        "version": VERSION,
        "prior_sha256": fw.sha_file(baseline),
        "focus_frames_sha256": fw.sha_file(directory / "frames.json"),
        "focus_masks_sha256": fw.sha_file(focus_cache / "index.json") if frames else None,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, result)
    if checks_path:
        checks_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(checks_path, {**checks, "machine_sha256": fw.sha_file(output)})
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("queue", "baseline", "cadastre", "full-cache", "work", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--models", type=Path, default=Path("scripts/ml/models/sam3"))
    cli.add_argument("--checks", type=Path)
    args = cli.parse_args()
    run(
        args.queue,
        args.baseline,
        args.cadastre,
        args.full_cache,
        args.work,
        args.models,
        args.out,
        checks_path=args.checks,
    )
