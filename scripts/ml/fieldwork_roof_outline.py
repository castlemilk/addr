"""Register one editable eave in Fieldwork and read it back in original aerial pixels."""

import argparse
import json
import math
import sqlite3
from pathlib import Path
from urllib.parse import urlencode

from shapely.affinity import affine_transform, translate
from shapely.errors import GEOSException
from shapely.geometry import LineString, Point, Polygon, box, shape

from . import fieldwork_review as fw
from .experiments.roof_benchmark import fieldwork_graphs
from .mooroolbark_register import BASE
from .scene_training import atomic_json
from .training.pull_artefacts import PullError, Remote, _token


class OutlineReviewNeeded(ValueError):
    """An actionable problem with the saved Fieldwork eave."""


def item_id(scene, obj):
    binding = [scene["id"], obj["id"], scene["model_signature"], scene["image_sha256"]]
    return "roof-eave-" + fw.sha256(fw.canonical(binding))[:24]


def linked_property(root, physical_id):
    db_path = root / BASE / "current.sqlite"
    if not db_path.is_file():
        return None
    with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            """SELECT DISTINCT c.pfi, c.government_property, c.title FROM aerial_site a
               JOIN coverage c ON c.surface=a.surface
               WHERE a.roof=? AND a.supported AND c.active AND c.numbered AND c.inside_boundary""",
            (physical_id,),
        ).fetchall()
    return dict(rows[0]) if len(rows) == 1 else None


def stage(root, scene_id, object_id, out):
    if not all(fw.ID_PATTERN.fullmatch(k) for k in (scene_id, object_id)):
        raise ValueError("Invalid scene or object")
    bound = fw.SceneBundle(root, fw.DEFAULT_PROJECT).scenes.verify_image(scene_id)
    scene = bound["model"]
    if (
        scene["model_signature"]
        != json.loads((root / "data/scenes" / scene_id / "latest.json").read_bytes())[
            "model_signature"
        ]
    ):
        raise ValueError("Recover the review on the current image before publishing this outline")
    obj = bound["objects"].get(object_id)
    if not obj or obj["kind"] != "building" or obj["status"] in ("superseded", "rejected"):
        raise ValueError("The selected object is no longer an active building")
    roof = Polygon(obj["ring"], obj.get("holes", []))
    width, height = scene["image_width"], scene["image_height"]
    if roof.is_empty or not roof.is_valid or not box(0, 0, width, height).covers(roof):
        raise ValueError("The source outline cannot be registered to this image")
    left, top, right, bottom = roof.bounds
    margin = max(12, math.ceil(0.27 * max(right - left, bottom - top)))
    x, y = max(0, math.floor(left) - margin), max(0, math.floor(top) - margin)
    w, h = min(width, math.ceil(right) + margin) - x, min(height, math.ceil(bottom) + margin) - y
    crop = fw.crop_png(bound["image"], (x, y, w, h))
    sha = fw.sha256(crop)
    image_sha = scene["image_sha256"]
    uid = item_id(scene, obj)
    physical_id = scene_id + "/" + object_id
    meta = {
        "reviewScope": "roof-eave",
        "worklist": "assisted-roof-graph",
        "physicalRoofId": physical_id,
        "sceneId": scene_id,
        "sourceObjectId": object_id,
        "sourceCropSha256": sha,
        "base": {"imageSha256": image_sha, "modelSignature": scene["model_signature"]},
        "crop": dict(
            x0=x,
            y0=y,
            width=w,
            height=h,
            sourceWidth=width,
            sourceHeight=height,
            sourceImageSha256=image_sha,
        ),
    }
    address = linked_property(root, physical_id)
    title = "Roof " + object_id[:8]
    if address:
        meta.update(pfi=address["pfi"], propertyId=address["government_property"])
        title = address["title"].split(" MOOROOLBARK")[0].title()
    case = out / uid
    case.mkdir(parents=True, exist_ok=True)
    (case / "original.png").write_bytes(crop)
    local = translate(roof, xoff=-x, yoff=-y)
    atomic_json(
        case / "eave.json",
        {
            "sourceSha256": sha,
            "eave": {
                "ring": list(local.exterior.coords),
                "holes": [list(r.coords) for r in local.interiors],
                "confidence": "uncertain",
            },
        },
    )
    manifest = case / "manifest.json"
    atomic_json(
        manifest,
        {
            "set": "mooroolbark-roof-eaves",
            "items": [
                {
                    "id": uid,
                    "title": title + " · Roof outline",
                    "metadata": meta,
                    "original": "original.png",
                    "drawing": "eave.json",
                    "assets": [],
                    "notes": "Edit the green Roof eave polygon along the visible roof edge. Keep small changes of direction and any open courtyard. Save the outline before assessing the valleys and apexes.",
                }
            ],
        },
    )
    return fieldwork_graphs.stage(manifest, case / "bundle", root)


def item_url(uid):
    return (
        fw.DEFAULT_REMOTE_URL
        + "/?"
        + urlencode({"project": fw.DEFAULT_PROJECT, "tag": "mooroolbark-roof-eaves", "item": uid})
    )


def read_item(uid):
    origin = fw.DEFAULT_REMOTE_URL
    return Remote(origin, _token(origin), timeout=12, retries=1).rpc("GetItem", {"id": uid})["item"]


def scene_eave(item, crop):
    label = fw.DEFAULT_PROJECT + "-roof-eave"
    marks = [m for m in item["annotations"] if m.get("labelId") == label]
    if len(marks) != 1 or marks[0]["geometry"]["type"] != "Polygon":
        raise OutlineReviewNeeded("The item needs one Roof eave polygon.")
    geometry = marks[0]["geometry"]
    if not geometry["coordinates"] or any(
        len(r) < 4 or r[0] != r[-1] for r in geometry["coordinates"]
    ):
        raise OutlineReviewNeeded("Close each boundary of the Roof eave polygon in Fieldwork.")
    polygon = shape(geometry)
    if (
        polygon.is_empty
        or polygon.has_z
        or not polygon.is_valid
        or not box(0, 0, 1, 1).covers(polygon)
    ):
        raise OutlineReviewNeeded("The eave or an interior gap is invalid.")
    return affine_transform(polygon, [crop["width"], 0, 0, crop["height"], crop["x0"], crop["y0"]])


def resolve(root, scene, obj, receipt, item):
    """Restore only the named eave. Folds, apex marks and notes never enter inference."""
    uid = item_id(scene, obj)
    base = receipt["document"]
    meta = base["metadata"]["addr"]
    crop = meta["crop"]
    if not (
        receipt["origin"] == fw.DEFAULT_REMOTE_URL
        and receipt["projectId"] == base["projectId"] == item["projectId"] == fw.DEFAULT_PROJECT
        and receipt["itemId"] == base["id"] == item["id"] == uid
        and item["revision"] >= receipt["revision"]
        and meta["reviewScope"] == "roof-eave"
        and meta["sceneId"] == scene["id"]
        and meta["sourceObjectId"] == obj["id"]
        and meta["physicalRoofId"] == scene["id"] + "/" + obj["id"]
        and meta["base"]
        == {"imageSha256": scene["image_sha256"], "modelSignature": scene["model_signature"]}
        and (crop["sourceWidth"], crop["sourceHeight"])
        == (scene["image_width"], scene["image_height"])
        and fw._roof_graph_receipt(base)
        and item["adapter"] == "image"
        and not item.get("crop")
        and item["source"] == base["source"]
        and all(
            item["metadata"]["addr"].get(k) == meta[k]
            for k in (
                "base",
                "crop",
                "physicalRoofId",
                "sourceObjectId",
                "sourceCropSha256",
                "sceneId",
                "reviewScope",
            )
        )
    ):
        raise OutlineReviewNeeded(
            "The Fieldwork item and this building no longer share the same image frame."
        )
    fieldwork_graphs.verify_scene_crop(root, meta, meta["sourceCropSha256"])
    status = item["status"]
    if status == "rejected":
        raise OutlineReviewNeeded("The outline was rejected in Fieldwork.")
    roof = scene_eave(item, crop)
    seed = scene_eave(base, crop)
    # Ring rotation, direction or redundant collinear vertices are not corrections.
    changed = not roof.equals(seed)
    if item["revision"] == receipt["revision"] and (changed or status != base["status"]):
        raise OutlineReviewNeeded("The eave changed without a matching Fieldwork revision.")
    if not changed and status != "approved":
        return None, {
            "state": "pending",
            "message": "Correct the flagged eave in Fieldwork before fitting roof lines.",
        }
    if roof.intersection(seed).area == 0:
        raise OutlineReviewNeeded("The edited outline needs a check against the selected building.")
    extent = box(crop["x0"], crop["y0"], crop["x0"] + crop["width"], crop["y0"] + crop["height"])
    if roof.distance(extent.boundary) < 1e-6:
        raise OutlineReviewNeeded(
            "The eave touches the image edge. A wider outline review is needed."
        )
    return roof, {
        "state": "approved" if status == "approved" else "draft",
        "changed": changed,
        "sha256": fw.sha256(roof.normalize().wkb),
        "ring": list(roof.exterior.coords)[:-1],
        "holes": [list(r.coords)[:-1] for r in roof.interiors],
        "message": (
            "Model fitted to the approved Fieldwork eave."
            if status == "approved"
            else "Model preview using the saved Fieldwork eave. The outline is awaiting review."
        ),
    }


def fits_eave(graph, roof, gsd):
    """Check full segments across recesses and holes, the face partition and all displayed apexes."""
    from .roof_shape_model import valid_layout

    # Allow 0.5 mm for rounding when the model serializes source-pixel vertices.
    tolerance_px = 0.0005 / gsd
    envelope = roof.buffer(tolerance_px)
    displayed_lines = [*graph["lines"], *graph.get("visibleSeams", []), *graph.get("terraceSteps", [])]
    if any(not envelope.covers(LineString(row["points"])) for row in displayed_lines):
        return False
    if any(not envelope.covers(Point(row["point"])) for row in graph.get("apexes", [])):
        return False
    spans = [s for row in graph["lines"] for s in row.get("faceSpans", [row])]
    if not all(envelope.covers(Polygon(f["ring"], f.get("holes", []))) for f in graph["roofFaces"]):
        return False
    return valid_layout({**graph, "lines": spans}, roof, gsd)


def query_if_registered(root, scene, obj, raw, photo, *, study=False, include_wing_spans=False):
    """Use only in the interactive review. Blind evaluation calls the ordinary model directly."""
    uid = item_id(scene, obj)
    receipt = root / "fieldwork-sync" / fw.DEFAULT_PROJECT / "review/items" / (uid + ".json")
    if not receipt.is_file():
        return None
    basis = {"url": item_url(uid), "itemId": uid, "trainingEligible": False}
    response = {
        "status": "fieldwork_outline",
        "sourceSha256": scene["image_sha256"],
        "outlineBasis": basis,
    }
    try:
        item = read_item(uid)
        basis["revision"] = item["revision"]
        roof, state = resolve(root.parent, scene, obj, json.loads(receipt.read_bytes()), item)
    except (PullError, OSError):
        basis.update(
            state="unavailable",
            message="Fieldwork could not verify the current eave. Refresh to retry.",
        )
        return response
    except OutlineReviewNeeded as exc:
        basis.update(state="invalid", message=str(exc))
        return response
    except (KeyError, ValueError, TypeError, GEOSException):
        basis.update(
            state="invalid",
            message="Check the source image and the single Roof eave polygon in Fieldwork.",
        )
        return response
    basis.update(state)
    if roof is None:
        return response
    from . import connected_pitch_study, pitch_outlet_model, scene_valley_cache
    from .scene_roof_network import grid

    engine = connected_pitch_study if study else pitch_outlet_model
    gsd = grid(scene)[1]
    directory = root.parent / ".run/scene-valley-drawings/fieldwork-eaves" / basis["sha256"]
    evidence = {"outlineSha256": basis["sha256"], "engine": engine.DIGEST(engine.__file__)}
    try:
        from .roof_valley_selection import for_scene
        from .roof_form_router import envelope_ok

        def pitched():
            return scene_valley_cache.predict(
                directory, scene["id"], obj["id"], raw, photo, roof, gsd, engine, evidence=evidence
            )

        graph = for_scene(root.parent, scene, photo, roof, gsd, pitched, lock_eave=True, include_wing_spans=include_wing_spans)
        if envelope_ok(graph, roof, gsd):
            response["modelRetrace"] = graph
            return response
    except (GEOSException, ValueError, ArithmeticError):
        pass
    basis.update(
        state="unfitted",
        message="The model could not fit a consistent set of faces inside the saved eave.",
    )
    return response


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    parser.add_argument("object")
    parser.add_argument("--out", type=Path, default=Path(".run/fieldwork-roof-eaves"))
    args = parser.parse_args()
    print(json.dumps(stage(Path("."), args.scene, args.object, args.out)))
