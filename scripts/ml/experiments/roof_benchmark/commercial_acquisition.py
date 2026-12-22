"""Find development cases for missing and supported commercial roofs using the registered ground lots."""

import json
import sqlite3
from collections import Counter
from contextlib import closing

from shapely.geometry import box, mapping, shape

from ... import fieldwork_review as fw
from ...mooroolbark_fieldwork import pixel_parts
from ...scene_confidence import geographic


def acquire(
    register,
    excluded_addresses,
    protected_ground,
    clean_frames,
    scenes,
    load_model,
    historical_images,
):
    """Nominate an entire site's crop using only its land and imagery. Roof evidence is a sampling stratum."""
    from shapely.strtree import STRtree

    blocked = STRtree([*protected_ground.geometries, *clean_frames.values()])
    counts, selected, pictures = Counter(), [], {}
    sql = """SELECT c.pfi,c.title,c.street,c.number,c.government_property,c.roof_evidence,c.scene,
                    s.geometry,i.signature,i.image_sha
             FROM coverage c LEFT JOIN surface s ON s.id=c.surface LEFT JOIN imagery i ON i.scene=c.scene
             WHERE c.active AND c.numbered AND c.zone_context='commercial' ORDER BY c.pfi"""
    with closing(sqlite3.connect(register.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        for row in db.execute(sql):
            counts["commercial_addresses"] += 1
            if row["pfi"] in excluded_addresses:
                counts["already_in_commercial_review"] += 1
                continue
            if not row["geometry"] or not row["signature"]:
                counts["needs_ground_or_image"] += 1
                continue
            land = shape(json.loads(row["geometry"]))
            if (
                land.geom_type not in {"Polygon", "MultiPolygon"}
                or land.is_empty
                or not land.is_valid
            ):
                counts["needs_ground_or_image"] += 1
                continue
            if len(blocked.query(land, predicate="intersects")):
                counts["ground_overlaps_earlier_material"] += 1
                continue
            sid, sha = row["scene"], row["image_sha"]
            model = load_model(scenes, sid, row["signature"])
            if (model["image_sha256"], model["model_signature"]) != (sha, row["signature"]):
                raise ValueError("register and original source differ for " + sid)
            width, height = model["image_width"], model["image_height"]
            parts = pixel_parts(land, model)
            rings = [list(p.exterior.coords) for p in parts]
            x, y, w, h = fw.crop_box(rings, model["meters_to_pixel"], width, height)
            if not all(box(x, y, x + w, y + h).buffer(1e-6).covers(p) for p in parts):
                counts["incomplete_parcel_in_frame"] += 1
                continue
            crop_ground = geographic(
                {"ring": [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]}, model
            )
            if len(blocked.query(crop_ground, predicate="intersects")):
                counts["review_crop_overlaps_earlier_material"] += 1
                continue
            image = scenes / sid / (sha + ".png")
            if fw.sha_file(image) != sha:
                raise ValueError("source photograph differs for " + sid)
            pixels = (
                image.read_bytes()
                if (x, y, w, h) == (0, 0, width, height)
                else fw.crop_png(image, (x, y, w, h))
            )
            name = f"acquisition-photos/{row['pfi']}.png"
            pictures[name] = pixels
            site = row["number"] + " " + row["street"]
            selected.append(
                {
                    "type": "Feature",
                    "geometry": mapping(land),
                    "properties": {
                        "pfi": row["pfi"],
                        "address": row["title"],
                        "registered_property": row["government_property"],
                        "address_group": site,
                        "geometry_scope": "registered ground only",
                        "role": "development annotation acquisition",
                        "site_roof_evidence": bool(row["roof_evidence"]),
                        "trainingEligible": False,
                        "prior_training_capture": (sid, sha) in historical_images,
                        "photo": name,
                        "crop_sha256": fw.sha256(pixels),
                        "source_image_sha256": sha,
                        "scene": sid,
                        "model_signature": row["signature"],
                        "native_crop_xywh": [x, y, w, h],
                    },
                }
            )
    features = {"type": "FeatureCollection", "features": selected}
    props = [r["properties"] for r in selected]
    summary = {
        **counts,
        "nominated_addresses": len(props),
        "numbered_site_groups": len({p["address_group"] for p in props}),
        "with_site_roof_evidence": sum(p["site_roof_evidence"] for p in props),
        "without_site_roof_evidence": sum(not p["site_roof_evidence"] for p in props),
        "on_prior_training_captures": sum(p["prior_training_capture"] for p in props),
    }
    return features, pictures, summary
