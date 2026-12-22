"""Stage commercial roof-covered property proposals for the Mooroolbark Fieldwork review queue."""

import argparse
import csv
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from shapely.geometry import Polygon, box, shape

from . import fieldwork_review as fw
from .mooroolbark_register import BASE
from .property_register import pack, valid_polygon
from .training.common import lonlat_to_pixel

FAMILY = fw.COMMERCIAL_FAMILY
SET_ID = fw.COMMERCIAL_SET


def polygons(g):
    if g is None or g.is_empty:
        return []
    return list(g.geoms) if g.geom_type == "MultiPolygon" else [g]


def pixel_parts(geometry, model):
    def ring(coords):
        return lonlat_to_pixel(coords, model).tolist()

    return [
        Polygon(ring(g.exterior.coords), [ring(h.coords) for h in g.interiors])
        for g in polygons(geometry)
    ]


def overlays(parts, clip, name, label, description, source):
    result = []
    for poly in parts:
        for g in polygons(valid_polygon(poly.intersection(clip))):
            rings = [
                [[x, y] for x, y in list(ring.coords)[:-1]] for ring in [g.exterior, *g.interiors]
            ]
            oid = f"{name}-{len(result) + 1}"
            obj = fw._object_copy(
                {},
                oid,
                "building" if label == "proposed" else "other",
                description,
                rings[0],
                rings[1:],
                "candidate",
                description,
                source=source,
            )
            result.append((obj, label))
    return result


def stage_feature(db, bundle, feature):
    pfi, p = feature["id"], feature["properties"]
    row = db.execute(
        """SELECT c.title,c.government_property,c.unit,s.geometry AS lot,h.*,i.image_sha,i.signature
        FROM coverage c JOIN surface s ON c.surface=s.id JOIN roof_cover h ON h.surface=s.id
        JOIN imagery i ON i.scene=h.scene WHERE c.active AND c.numbered AND c.zone_context='commercial' AND c.pfi=?""",
        (pfi,),
    ).fetchone()
    if (
        not row
        or not row["review_only"]
        or p["training_eligible"] is not False
        or (
            row["title"],
            row["government_property"],
            row["scene"],
            row["image_sha"],
            row["signature"],
            json.loads(row["mapped_ids"]),
            json.loads(row["aerial_ids"]),
            json.loads(row["geometry"]),
            row["minimum_score"],
            row["agreement"],
            row["lot_share"],
        )
        != (
            p["address"],
            p["vicmap_property"],
            p["scene"],
            p["image_sha256"],
            p["model_signature"],
            p["mapped_buildings"],
            p["model_observations"],
            feature["geometry"],
            p["minimum_model_score"],
            p["on_property_iou"],
            p["fraction_of_property"],
        )
    ):
        raise ValueError(f"Stale or unbound commercial roof proposal for {pfi}")
    sd = bundle.scenes.verify_image(row["scene"])
    model = sd["model"]
    if (model["model_signature"], model["image_sha256"]) != (row["signature"], row["image_sha"]):
        raise ValueError(f"Image or model changed for {pfi}")
    title = row["title"]
    group = db.execute(
        """SELECT g.* FROM premise_roof g JOIN premise_member m ON m.roof=g.id
        WHERE m.pfi=? AND g.review_only AND g.aerial IN (SELECT value FROM json_each(?))
        AND g.mapped IN (SELECT value FROM json_each(?))""",
        (pfi, row["aerial_ids"], row["mapped_ids"]),
    ).fetchall()
    if len(group) > 1:
        raise ValueError(f"Ambiguous physical group for {pfi}")
    group = group[0] if group else None
    others = (
        []
        if not group
        else list(
            db.execute(
                """SELECT c.pfi,c.title,c.government_property,s.geometry
        FROM premise_member m JOIN coverage c ON c.pfi=m.pfi JOIN surface s ON s.id=c.surface
        WHERE m.roof=? AND c.pfi<>? ORDER BY c.pfi""",
                (group["id"], pfi),
            )
        )
    )
    lot = shape(json.loads(row["lot"]))
    others.sort(
        key=lambda r: (lot.centroid.distance(shape(json.loads(r["geometry"])).centroid), r["pfi"])
    )
    proposed = pixel_parts(shape(feature["geometry"]), model)
    layers = []
    for aid in p["model_observations"]:
        raw = db.execute("SELECT geometry FROM aerial WHERE id=?", (aid,)).fetchone()[0]
        layers.append(
            (
                pixel_parts(shape(json.loads(raw)), model),
                "source-" + aid.split("/")[-1],
                "current",
                "Aerial roof detection in this view",
                "sam3-text-onnx",
            )
        )
    nearby = []
    for r in others[:2]:
        parts = pixel_parts(shape(json.loads(r["geometry"])), model)
        nearby.extend(parts)
        layers.append((parts, f"near-{r['pfi']}", "unit", r["title"], "vicmap-property"))
    own = pixel_parts(lot, model)
    layers.append(
        (own, f"property-{pfi}", "lot", f"Registered property for {title}", "vicmap-property")
    )
    layers.append(
        (
            proposed,
            f"new-{pfi}",
            "proposed",
            f"Proposed roof-covered portion of {title}",
            "agent-proposal:commercial-roof-cover",
        )
    )
    focus = [list(g.exterior.coords) for g in [*proposed, *own, *nearby]]
    x, y, w, h = fw.crop_box(
        focus, model["meters_to_pixel"], model["image_width"], model["image_height"]
    )
    clip = box(x, y, x + w, y + h)
    if any(not clip.buffer(1e-6).covers(g) for g in proposed):
        raise ValueError(f"Source frame cuts off the proposed portion for {pfi}")
    objects = [
        obj
        for parts, key, label, description, source in layers
        for obj in overlays(parts, clip, key, label, description, source)
    ]
    target_ids = [obj["id"] for obj, label in objects if label == "proposed"]
    if len(target_ids) != len(proposed):
        raise ValueError(f"Lost a roof-covered component for {pfi}")
    proposal_sha = fw.sha256(fw.canonical(feature))
    item_id = f"commercial-roof-{pfi}-{proposal_sha[:12]}"
    neighbours = [r["title"].split(" MOOROOLBARK")[0] for r in others]
    context = (
        "Other premises proposed under this roof include " + ", ".join(neighbours) + "."
        if neighbours
        else "A specific shared-roof group still needs review."
    )
    notes = (
        f"# Does the cyan roof-covered area belong to the registered property for {title}? "
        f"Red marks that property. Grey shows the aerial roof detection. Amber outlines nearby premises. {context}\n"
        "# Approve the item if the pictured portion matches this address. Reject for a wrong property. "
        "For a partial match or uncertain unit boundary, leave it in review and record the reason in notes. "
        "Where possible name the correct shop or unit and the supporting evidence. "
        "Internal tenancy boundaries and exclusive roof ownership need separate evidence."
    )
    meta = {
        "pfi": pfi,
        "propertyId": row["government_property"],
        "unit": row["unit"],
        "proposalId": proposal_sha,
        "scope": p["scope"],
        "trainingEligible": False,
        "mappedBuildings": p["mapped_buildings"],
        "modelObservations": p["model_observations"],
        "targetIds": target_ids,
        "minimumModelScore": row["minimum_score"],
        "onPropertyAgreement": row["agreement"],
        "areaM2": row["area_m2"],
        "fractionOfProperty": row["lot_share"],
        "roofGroup": group["id"] if group else None,
        "otherPremises": [
            {"addressPfi": r["pfi"], "title": r["title"], "propertyId": r["government_property"]}
            for r in others
        ],
    }
    item = bundle._scene_item(
        item_id,
        "Commercial roof · " + title,
        FAMILY,
        meta,
        sd,
        objects,
        [],
        focus,
        [SET_ID, "commercial-roof", "property-portion"],
        notes,
    )
    fw.check_item(item, {bundle.label_id(label["suffix"]) for label in fw.LABELS})


def stage(proposals, out, root=Path(".")):
    data = json.loads(proposals.read_bytes())
    features = data["features"]
    if (
        data["type"] != "FeatureCollection"
        or not features
        or len({f["id"] for f in features}) != len(features)
    ):
        raise ValueError("Expected unique official address IDs in the proposal collection")
    bundle = fw.SceneBundle(root, fw.DEFAULT_PROJECT, SET_ID)
    with closing(sqlite3.connect(f"file:{root / BASE / 'current.sqlite'}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        for feature in sorted(features, key=lambda f: f["id"]):
            stage_feature(db, bundle, feature)
    labels = [
        label for label in fw.LABELS if label["suffix"] in ("current", "unit", "lot", "proposed")
    ]
    return fw.write_bundle(
        bundle,
        {"proposals": {"path": str(proposals), "sha256": fw.sha_file(proposals)}},
        out,
        labels,
    )


def verify(bundle, out, root=Path(".")):
    """Read back each item and original asset, then publish a source-bound local link index."""
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    if manifest["set"] != SET_ID or manifest["projectId"] != fw.DEFAULT_PROJECT:
        raise ValueError("Expected the Mooroolbark commercial Fieldwork bundle")
    src = manifest["inputs"]["proposals"]
    if fw.sha_file(root / src["path"]) != src["sha256"]:
        raise ValueError("The original proposal collection changed")
    features = {f["id"]: f for f in json.loads((root / src["path"]).read_bytes())["features"]}
    client = fw.Client(
        fw.DEFAULT_REMOTE_URL, fw.guard_origin(fw.DEFAULT_REMOTE_URL, True, root=root)
    )
    seen, catalog, rows = set(), {}, []
    for item_id in manifest["items"]:
        staged = json.loads((bundle / "items" / (item_id + ".json")).read_bytes())
        status, result = client.rpc("GetItem", {"id": item_id})
        item = result.get("item", {})
        if (
            status != 200
            or item.get("id") != item_id
            or item.get("projectId") != fw.DEFAULT_PROJECT
            or item["source"] != staged["source"]
            or not fw.same_document(
                {"metadata": item["metadata"]}, {"metadata": staged["metadata"]}
            )
        ):
            raise ValueError(f"Live Fieldwork source or property changed for {item_id}")
        if item["revision"] == 1 and not fw.same_document(item, staged):
            raise ValueError(f"Created annotations differ from staged annotations for {item_id}")
        for digest in manifest["itemAssets"][item_id]:
            if digest in seen:
                continue
            code, _, data = client.request("GET", f"/api/v1/assets/{digest}")
            if code != 200 or fw.sha256(data) != digest:
                raise ValueError(f"Live crop or reference frame failed verification for {item_id}")
            seen.add(digest)
        meta = item["metadata"]["addr"]
        pfi = meta["pfi"]
        feature = features[pfi]
        if fw.sha256(fw.canonical(feature)) != meta["proposalId"] or pfi in catalog:
            raise ValueError(f"Unbound or duplicate proposal for {pfi}")
        catalog[pfi] = {
            "item": item_id,
            "property": meta["propertyId"],
            "image": meta["base"]["imageSha256"],
            "model": meta["base"]["modelSignature"],
            "scene": meta["sceneId"],
            "geometry": fw.sha256(pack(feature["geometry"]).encode()),
            "group": meta["roofGroup"],
        }
        rows.append(
            {
                "address": feature["properties"]["address"],
                "address_pfi": pfi,
                "property_id": meta["propertyId"],
                "roof_group": meta["roofGroup"],
                "other_premises": " | ".join(n["title"] for n in meta["otherPremises"]),
                "roof_covered_m2": round(meta["areaM2"], 1),
                "revision": item["revision"],
                "status": item["status"],
                "fieldwork": f"{fw.DEFAULT_REMOTE_URL}/?project={fw.DEFAULT_PROJECT}&item={item_id}",
            }
        )
    if set(catalog) != set(features):
        raise ValueError("The verified release does not cover the original proposal collection")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "commercial-roofs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    release = {
        "project": fw.DEFAULT_PROJECT,
        "origin": fw.DEFAULT_REMOTE_URL,
        "verifiedAt": fw.now_iso(),
        "stage": manifest["stageSha"],
        "assets": len(seen),
        "items": catalog,
    }
    fw.write_json(root / BASE / "commercial-fieldwork.json", release)
    fw.write_json(out / "fieldwork-verification.json", release)
    return {
        "items": len(rows),
        "assets": len(seen),
        "statuses": sorted({r["status"] for r in rows}),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--proposals", type=Path)
    modes.add_argument("--verify-stage", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            verify(args.verify_stage, args.out)
            if args.verify_stage
            else stage(args.proposals, args.out)
        )
    )
