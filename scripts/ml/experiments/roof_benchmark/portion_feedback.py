"""Measure the original and latest shop portion against an explicitly checked Fieldwork portion."""

from shapely.affinity import affine_transform
from shapely.geometry import Polygon, box, mapping, shape
from shapely.ops import unary_union

from ...commercial_outline_corrections import to_geo
from ...mooroolbark_support import overlap


def portion_pixels(doc, feedback=None):
    meta = doc["metadata"]["addr"]
    x, y, w, h = (meta["crop"][k] for k in ("x0", "y0", "width", "height"))
    window = box(x, y, x + w, y + h)
    marks = {m["id"]: m for m in doc["annotations"]}
    targets = meta["targetIds"]
    if not targets or len(set(targets)) != len(targets) or not set(targets) <= marks.keys():
        raise ValueError("missing or duplicate target components")
    parts = []
    for key in targets:
        change = (feedback or {}).get(key, {})
        if change.get("geometry"):
            rings = change.get("editedRingFrame")
            if not rings:
                raise ValueError("missing native geometry for edited target")
            p = Polygon(rings[0], rings[1:])
        else:
            p = affine_transform(shape(marks[key]["geometry"]), [w, 0, 0, h, x, y])
        if (
            p.geom_type not in {"Polygon", "MultiPolygon"}
            or not p.is_valid
            or p.is_empty
            or p.area <= 0
            or not window.buffer(1e-6).covers(p)
        ):
            raise ValueError("invalid or out-of-frame checked target")
        parts.append(p)
    return unary_union(parts)


def assessed_feature(row, original, latest, decision, model):
    meta = latest["metadata"]["addr"]
    event = decision["fieldwork"]
    if not (
        decision.get("allTargetGeometryChecked") is True
        and not any(decision.get(k) for k in ("conflict", "unread", "contextFeedback"))
        and decision.get("itemStatus") != "rejected"
        and decision.get("trainingEligible") is False
        and set(decision.get("checkedTargetIds", [])) == set(meta["targetIds"])
        and all(
            decision.get(k) == meta[k]
            for k in ("pfi", "propertyId", "roofGroup", "proposalId", "scope", "sceneId")
        )
        and latest["revision"] < event["humanRevision"] <= event["revision"] == row["revision"]
    ):
        raise ValueError("checked decision does not bind the current shop portion")
    targets = decision["targetFeedback"]
    if any(k not in targets for k in meta["targetIds"]):
        raise ValueError("missing checked component")
    ref = portion_pixels(latest, targets)
    before, after = portion_pixels(original), portion_pixels(latest)
    (ax, ay), (bx, by), (cx, cy) = model["pixel_to_meters"]
    transform = [ax, bx, ay, by, cx, cy]
    reference_m = affine_transform(ref, transform)

    def measurements(geometry):
        metres = affine_transform(geometry, transform)
        return {
            "iou": overlap(metres, reference_m),
            "boundary_hausdorff_m": metres.boundary.hausdorff_distance(reference_m.boundary),
        }

    return {
        "type": "Feature",
        "id": row["item"],
        "geometry": mapping(to_geo(ref, model)),
        "properties": {
            "address": row["address"],
            "pfi": meta["pfi"],
            "registered_property": meta["propertyId"],
            "roof_group": meta["roofGroup"],
            "scope": meta["scope"],
            "item": row["item"],
            "original_item": row["original_item"],
            "proposal": meta["proposalId"],
            "source": "human:fieldwork",
            "assisted_review": True,
            "trainingEligible": False,
            "source_image": meta["base"]["imageSha256"],
            "crop": latest["source"]["imageSha256"],
            "model_signature": meta["base"]["modelSignature"],
            "fieldwork": event,
            "targets": sorted(meta["targetIds"]),
            "human_redrew_geometry": any(t.get("geometry") for t in targets.values()),
            "original": measurements(before),
            "latest": measurements(after),
        },
    }
