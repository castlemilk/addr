"""Extract image-supported roof proposals from a registered Fieldwork dwelling crop."""

import argparse
import io
import math
import signal
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely.affinity import affine_transform, scale
from shapely.errors import GEOSException
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

from ... import fieldwork_review as fw
from ...mooroolbark_roof_matcher import read
from ...scene_training import atomic_json
from ...segmentation import iter_polygons
from . import roof_graph_review, roof_network_fit
from .reviews import unique_line_matches
from .structure import from_image, timeout_handler

COLOURS = {"ridge": "#ffca51", "hip": "#5ee6ff", "valley": "#ee86fa", "apex": "#fff9de"}


def compare_visible(proposal, reference):
    """Positive-only comparison on one crop. Unobserved stretches cannot establish false positives."""
    if proposal["crop_sha256"] != reference["sourceSha256"]:
        raise ValueError("Line reference belongs to a different image")
    gsd = proposal["gsd_m"]
    results = {}
    for kind in ("ridge", "hip", "valley"):
        observed = [
            np.asarray(line["points"], dtype=float) * gsd
            for line in reference["lines"]
            if line["kind"] == kind and line["confidence"] == "visible"
        ]
        predicted = [
            np.asarray(shape(feature["geometry"]).coords) * gsd
            for feature in proposal["features"] if feature["kind"] == kind
        ]
        results[kind] = {
            "visible_typed_segments": len(observed),
            "proposed_segments": len(predicted),
            "one_to_one_matches": unique_line_matches(observed, predicted),
        }
    return results


def source_crop(item, root):
    meta = item["metadata"]["addr"]
    crop = meta["crop"]
    source = meta["base"]["imageSha256"]
    original = root / "data/scenes" / meta["sceneId"] / (source + ".png")
    if fw.sha_file(original) != source or crop["sourceImageSha256"] != source:
        raise ValueError("Original scene and review crop disagree")
    bounds = tuple(crop[k] for k in ("x0", "y0", "width", "height"))
    raw = fw.crop_png(original, bounds)
    if fw.sha256(raw) != item["source"]["image"]["sha256"]:
        raise ValueError("Review image changed")
    return Image.open(io.BytesIO(raw)).convert("RGB")


def image_proposal(image, eave, gsd):
    w, h = image.size
    if (
        gsd <= 0
        or not eave.is_valid
        or eave.area <= 0
        or not box(0, 0, w, h).buffer(0.001).covers(eave)
    ):
        raise ValueError("Invalid eave or image grid")
    # Work in a metric grid centred on the crop. The actual pixels are never resampled.
    metric = affine_transform(eave, [gsd, 0, 0, -gsd, -w * gsd / 2, h * gsd / 2])
    model = from_image(metric, image, gsd)
    parts = []
    faces = []
    for feature in model["features"]:
        part = affine_transform(shape(feature["geometry"]), [1 / gsd, 0, 0, -1 / gsd, w / 2, h / 2])
        row = {"kind": feature["kind"], "geometry": mapping(part)}
        if feature["kind"] == "face":
            faces.append(part)
            row.update(pitch_deg=None, pitch_evidence="no registered roof-surface height")
        parts.append(row)
    face_union = unary_union(faces)
    folds = [
        {"kind": part["kind"], "points": part["geometry"]["coordinates"]}
        for part in parts if part["kind"] in ("ridge", "hip", "valley")
    ]
    return {
        "status": model["status"],
        "family": model["family"],
        "family_uncertain": model["family_uncertain"],
        "eave": mapping(eave),
        "features": parts,
        "coordinate_frame": "original crop pixels; origin top left",
        "evidence": "aerial model conditional on the supplied eave",
        "face_coverage": face_union.intersection(eave).area / eave.area,
        "overlapping_face_area_m2": max(0.0, sum(f.area for f in faces) - face_union.area) * gsd**2,
        "measured_pitch_faces": 0,
        "hip_review": roof_graph_review.propose(image, eave, folds, gsd),
        "roof_network_review": roof_network_fit.fit(image, eave, folds, gsd),
    }


def overlay(image, proposal):
    image = image.copy()
    draw = ImageDraw.Draw(image)
    for p in iter_polygons(shape(proposal["eave"])):
        for ring in (p.exterior, *p.interiors):
            draw.line(list(ring.coords), fill="#52f1a0", width=2)
    for feature in proposal["features"]:
        kind = feature["kind"]
        if kind not in COLOURS:
            continue
        g = shape(feature["geometry"])
        if kind == "apex":
            draw.ellipse((g.x - 1.5, g.y - 1.5, g.x + 1.5, g.y + 1.5), fill=COLOURS[kind])
        else:
            draw.line(list(g.coords), fill=COLOURS[kind], width=2)
    for hip in proposal.get("hip_review", {}).get("candidates", []):
        start, end = np.asarray(hip["points"])
        length = np.linalg.norm(end - start)
        unit = (end - start) / length
        for offset in np.arange(0, length, 6):
            draw.line([tuple(start + unit * offset), tuple(start + unit * min(offset + 3, length))],
                      fill=COLOURS["hip"], width=1)
    return image


def run(staging, out, *, root=Path(".")):
    batch = read(staging)
    results = {}
    out.mkdir(parents=True, exist_ok=True)
    stage = Path(batch["stage"])
    handler = signal.signal(signal.SIGALRM, timeout_handler)
    try:
        for case, entry in batch["items"].items():
            if entry["role"] != "assisted" or not entry["targets"]:
                continue
            item = read(stage / "items" / (entry["id"] + ".json"))
            meta = item["metadata"]["addr"]
            if (
                item["id"] != entry["id"]
                or meta["worklist"] != "residential-pilot"
                or meta["targetIds"] != entry["targets"]
                or not fw._residential_roof_receipt(item)
            ):
                raise ValueError("Invalid assisted source binding")
            annotations = [m for m in item["annotations"] if m["id"] in entry["targets"]]
            if (
                len(annotations) != 1
                or annotations[0]["labelId"] != item["projectId"] + "-proposed"
            ):
                raise ValueError("Expected one proposed main roof")
            image = source_crop(item, root)
            source = item["source"]["image"]["sha256"]
            if source != entry["src"]:
                raise ValueError("Staged image differs")
            eave = scale(shape(annotations[0]["geometry"]), *image.size, origin=(0, 0))
            scene = read(
                root
                / "data/scenes"
                / meta["sceneId"]
                / "models"
                / (meta["base"]["modelSignature"] + ".json")
            )
            if (
                scene["image_sha256"] != meta["base"]["imageSha256"]
                or scene["model_signature"] != meta["base"]["modelSignature"]
            ):
                raise ValueError("Different archived model frame")
            axes = np.asarray(scene["pixel_to_meters"][:2], dtype=float)
            gsd = math.sqrt(abs(np.linalg.det(axes)))
            if not np.allclose(axes @ axes.T, np.eye(2) * gsd**2, rtol=0.005, atol=1e-8):
                raise ValueError("Pilot image has a non-square metric grid")
            try:
                signal.setitimer(signal.ITIMER_REAL, 35)
                proposal = image_proposal(image, eave, gsd)
            except (TimeoutError, ArithmeticError, RuntimeError, ValueError, GEOSException) as exc:
                proposal = {
                    "status": "unresolved",
                    "eave": mapping(eave),
                    "features": [],
                    "reason": str(exc),
                    "measured_pitch_faces": 0,
                }
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            proposal.update(
                case=case,
                item_id=item["id"],
                address=meta["streetAddress"],
                crop_sha256=source,
                scene_sha256=scene["image_sha256"],
                model_signature=scene["model_signature"],
                eave_sha256=fw.sha256(fw.canonical(annotations[0]["geometry"])),
                gsd_m=gsd,
                image_size=list(image.size),
                training_eligible=False,
            )
            dest = out / case
            dest.mkdir(exist_ok=True)
            atomic_json(dest / "roof-structure.json", proposal)
            overlay(image, proposal).save(dest / "roof-structure.png")
            results[case] = {
                "status": proposal["status"],
                "features": len(proposal["features"]),
                "sha256": fw.sha_file(dest / "roof-structure.json"),
            }
    finally:
        signal.signal(signal.SIGALRM, handler)
    atomic_json(out / "index.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.staging, args.out))
