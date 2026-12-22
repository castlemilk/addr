"""Stage editable roof eaves, folds, faces and apexes on their original Fieldwork images."""

import argparse
import json
import re
from pathlib import Path

from PIL import Image
from shapely.affinity import scale
from shapely.geometry import LineString, Point, Polygon, mapping

from ... import fieldwork_review as fw

LABELS = [
    fw._label("roof-eave", "Roof eave", "#209665"),
    fw._label("roof-face", "Roof face", "#54b9ad"),
    fw._label("roof-ridge", "Ridge", "#eeb52f"),
    fw._label("roof-hip", "Hip", "#28b5e0"),
    fw._label("roof-valley", "Valley", "#d760da"),
    fw._label("roof-unknown", "Seam of uncertain type", "#9696a6"),
    fw._label("roof-level-step", "Change of roof level", "#df753b"),
    fw._label("roof-apex", "Apex or ridge junction", "#a57930"),
]


def features(drawing):
    """Keep feature types and uncertainty through the native editor round trip."""
    if eave := drawing.get("eave"):
        yield (
            "eave",
            Polygon(eave["ring"], eave.get("holes", [])),
            eave.get("confidence", "uncertain"),
            eave,
        )
    for face in drawing.get("faces", []):
        yield "face", Polygon(face["ring"], face.get("holes", [])), face["confidence"], face
    for edge in drawing.get("lines", []):
        yield edge["kind"].replace("_", "-"), LineString(edge["points"]), edge["confidence"], edge
    for apex in drawing.get("apexes", []):
        yield "apex", Point(apex["point"]), apex["confidence"], apex


def annotations(drawing, width, height, project):
    marks = []
    for kind, geo, confidence, feature in features(drawing):
        norm = scale(geo, 1 / width, 1 / height, origin=(0, 0))
        props = {"roofFeature": kind, "confidence": confidence, "trainingEligible": False}
        if "component" in feature:
            props["physicalComponent"] = feature["component"]
        marks.append(
            {
                "id": f"{kind}-{len(marks) + 1}",
                "labelId": f"{project}-roof-{kind}",
                "geometry": mapping(norm),
                "properties": props,
            }
        )
    return marks


def verify_scene_crop(root, meta, digest):
    """Recreate the review image at its declared position on the archived full scene."""
    scene = meta["sceneId"]
    source_sha = meta["base"]["imageSha256"]
    crop = meta["crop"]
    if not fw.ID_PATTERN.fullmatch(scene) or not re.fullmatch("[0-9a-f]{64}", source_sha):
        raise ValueError("Archived source identity is invalid")
    source = Path(root) / "data" / "scenes" / scene / f"{source_sha}.png"
    if (
        crop["sourceImageSha256"] != source_sha
        or not source.is_file()
        or fw.sha_file(source) != source_sha
    ):
        raise ValueError(f"Archived source does not match {scene}")
    with Image.open(source) as image:
        if image.size != (crop["sourceWidth"], crop["sourceHeight"]):
            raise ValueError(f"Archived source dimensions differ for {scene}")
    box = tuple(crop[key] for key in ("x0", "y0", "width", "height"))
    if fw.sha256(fw.crop_png(source, box)) != digest:
        raise ValueError(f"Original crop differs at the declared position on {scene}")


def stage(manifest, out, root=Path(".")):
    batch = json.loads(manifest.read_bytes())
    base = manifest.parent
    bundle = fw.SceneBundle(root, fw.DEFAULT_PROJECT, batch["set"])
    allowed = {bundle.label_id(label["suffix"]) for label in LABELS}
    inputs = {}
    for row in batch["items"]:
        path = base / row["original"]
        image_data = path.read_bytes()
        image_sha = fw.sha256(image_data)
        width, height = fw.png_size(image_data)
        meta = dict(row["metadata"])
        if image_sha != meta["sourceCropSha256"]:
            raise ValueError(f"Different original image for {row['id']}")
        flags = meta["worklist"]
        clean = flags == "independent-roof-graph"
        if clean and ("drawing" in row or any(a["role"] != "clean" for a in row["assets"])):
            raise ValueError("Independent drawing received an assisted source")
        marks = []
        if not clean:
            drawing = json.loads((base / row["drawing"]).read_bytes())
            if drawing["sourceSha256"] != image_sha:
                raise ValueError(f"Different drawing frame for {row['id']}")
            marks = annotations(drawing, width, height, bundle.project)
        ref = bundle._blob(image_data, "image/png", f"{bundle.set_id}/{row['id']}/original.png")
        source = {**ref, "width": width, "height": height, "assets": []}
        for a in row["assets"]:
            asset = base / a["path"]
            r = bundle._blob(
                asset.read_bytes(), a["contentType"], f"{bundle.set_id}/{row['id']}/{asset.name}"
            )
            source["assets"].append({**r, "title": a["title"], "kind": "Evidence"})
        item = {
            "id": row["id"],
            "projectId": bundle.project,
            "title": row["title"],
            "adapter": "image",
            "source": source,
            "notes": row["notes"],
            "status": "unreviewed",
            "tags": [bundle.set_id, flags],
            "annotations": marks,
            "metadata": {
                "addr": {
                    **meta,
                    "family": fw.ROOF_GRAPH_FAMILY,
                    "kind": "review-proposal",
                    "set": bundle.set_id,
                    "schemaVersion": 1,
                    "trainingEligible": False,
                }
            },
        }
        fw.check_item(item, allowed)
        verify_scene_crop(root, meta, image_sha)
        bundle.out_items.append(item)
        inputs[row["id"]] = {"path": str(path), "sha256": image_sha}
    return fw.write_bundle(bundle, inputs, out, LABELS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(stage(args.manifest, args.out)))
