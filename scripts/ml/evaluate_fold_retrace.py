"""Replay the RGB fold model on frozen local edits, an assisted trace and the Mooroolbark review queue."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon

from . import fold_retrace
from . import scene_roof_network as network
from .experiments.roof_benchmark.fold_coverage import coverage
from .query_scene_folds import query
from .reference_registry import LABEL_TIERS, review_tier
from .scene_fold_evidence import measure, observed_segments
from .scene_fold_model import compose
from .scene_training import atomic_json

DOCS = Path("docs/mooroolbark-residential")
EXAMPLE = DOCS / "255a-manchester"
HUMANS = DOCS / "roof-network-rollout/human-edits.json"


def read(path):
    return json.loads(path.read_bytes())


def typed_lengths(lines, references, frame):
    out = {}
    for kind in fold_retrace.KINDS[1:]:
        measured = [p for k, p in references if k == kind]
        predicted = [
            (np.c_[r["points"], [1, 1]] @ frame).tolist() for r in lines if r["kind"] == kind
        ]
        metric = coverage(measured, predicted)
        out[kind] = {
            "referenceM": metric["human"]["totalM"],
            "coveredM": metric["human"]["matchedM"],
            "predictedM": metric["proposed"]["totalM"],
            "overlapM": metric["proposed"]["matchedM"],
        }
    return out


def summary(rows):
    rows = list(rows)
    return {
        k: round(sum(x[k] for x in rows), 3)
        for k in ("referenceM", "coveredM", "predictedM", "overlapM")
    }


def render(path, photo, crop, variants):
    x, y, w, h = crop
    scale = 4
    chip = (
        photo.crop((x, y, x + w, y + h))
        .convert("RGB")
        .resize((w * scale, h * scale), Image.Resampling.BICUBIC)
    )
    page = Image.new("RGB", (w * scale * len(variants), h * scale + 78), "#172524")
    ink = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=20)
    small = ImageFont.load_default(size=15)
    for i, (name, lines) in enumerate(variants):
        im = chip.copy()
        draw = ImageDraw.Draw(im)
        for row in lines:
            colour = {"ridge": "#77edaa", "hip": "#57deef", "valley": "#e9b6ff"}.get(
                row.get("kind"), "#ffffff"
            )
            a, b = (np.asarray(row["points"]) - [x, y]) * scale
            if not row.get("kind"):
                size = np.linalg.norm(b - a)
                for t in np.arange(0, size, 10):
                    draw.line(
                        [
                            tuple(a + (b - a) * t / size),
                            tuple(a + (b - a) * min(t + 5, size) / size),
                        ],
                        fill=colour,
                        width=2,
                    )
            else:
                draw.line([tuple(a), tuple(b)], fill=colour, width=3)
        xx = i * w * scale
        page.paste(im, (xx, 42))
        ink.text((xx + 10, 9), name, fill="white", font=font)
    ink.text(
        (10, h * scale + 50),
        "Green   ridge      Cyan   hip      Purple   valley      White dashes   unclassified seam",
        fill="white",
        font=small,
    )
    page.save(path)


def example(root, out):
    fixture = read(EXAMPLE / "source.json")
    scene, obj = fixture["scene"], fixture["object"]
    photo = network.read_source(root / "scenes" / scene["id"], scene)
    result = query(root, scene["id"], obj["id"], scene["model_signature"], specialist=False)
    if result["status"] != "image_reviewed":
        raise ValueError("The independent assisted reference is unavailable")
    learned = result["modelRetrace"]
    gsd = network.grid(scene)[1]
    frame = np.array([[gsd, 0], [0, gsd], [0, 0]])
    ref = [
        (line["kind"], (np.c_[line["points"], [1, 1]] @ frame).tolist())
        for line in result["revised"]
    ]
    origin, detected = observed_segments(photo, Polygon(obj["ring"], obj.get("holes") or []), gsd)
    draws = {
        "saved": result["before"],
        "model": learned["lines"],
        "combined": result["modelDrawing"]["lines"],
        "assisted": result["revised"],
    }
    scores = {}
    for key, lines in draws.items():
        optical = measure(lines, detected, origin, gsd)
        scores[key] = {
            "typedSegments": len(lines),
            "perKind": dict(Counter(line["kind"] for line in lines)),
            "typedM": optical["measuredM"],
            "opticallyAlignedM": optical["supportedM"],
            "opticallyAlignedShare": optical["supportedShare"],
            "typedAgainstAssisted": summary(typed_lengths(lines, ref, frame).values()),
        }
    render(
        out / "255a-model-comparison.png",
        photo,
        fixture["crop"],
        [
            ("Earlier model", draws["saved"]),
            ("Trained RGB model", learned["lines"] + learned["visibleSeams"]),
            ("AI-assisted retrace", draws["assisted"] + result["visibleSeams"]),
        ],
    )
    return {
        "scene": scene["id"],
        "object": obj["id"],
        "sourceSha256": scene["image_sha256"],
        "checkpointSha256": learned["checkpointSha256"],
        "implementationSha256": learned["implementationSha256"],
        "modelDrawing": learned,
        "combinedStrategy": result["modelDrawing"]["strategy"],
        "unclassifiedInReference": len(result["visibleSeams"]),
        "scores": scores,
    }


def human_rows(root):
    rows = []
    for record in read(HUMANS)["cases"]:
        directory = root / "scenes" / record["scene"]
        review_file = directory / "review.json"
        if hashlib.sha256(review_file.read_bytes()).hexdigest() != record["reviewSha256"]:
            raise ValueError(f"Frozen review changed for {record['scene']}")
        review, scene = read(review_file), read(directory / "latest.json")
        if (
            scene["model_signature"] != record["signature"]
            or scene["image_sha256"] != record["sourceSha256"]
            or review["model_signature"] != scene["model_signature"]
        ):
            raise ValueError("Frozen capture changed")
        original = next(o for o in scene["objects"] if o["id"] == record["modelObject"])
        edit = next(o for o in review["objects"] if o["id"] == record["reviewObject"])
        tier, _, independent = review_tier(
            edit, original["ring"], model_verified=True, model_holes=original.get("holes") or []
        )
        if tier not in LABEL_TIERS or not independent:
            raise ValueError("Human reference unavailable")
        frame = np.asarray(scene["pixel_to_meters"])
        marks = edit["roof_line_edits"]
        refs = [
            (e["kind"], [marks["vertices"][e[k]][:2] for k in ("a", "b")]) for e in marks["edges"]
        ]
        photo = network.read_source(directory, scene)
        pred = fold_retrace.scene_prediction(scene, original, photo, specialist=False)
        base = network.machine_lines(original, network.grid(scene)[0])
        combined = (
            compose(scene, original, photo, pred)
            if pred
            else {"lines": base, "strategy": "geometry"}
        )
        scores = {
            "saved": typed_lengths(base, refs, frame),
            "combined": typed_lengths(combined["lines"], refs, frame),
            "model": typed_lengths(pred["lines"] if pred else [], refs, frame),
        }
        rows.append(
            {
                "scene": scene["id"],
                "object": original["id"],
                "humanReviewSha256": record["reviewSha256"],
                "checked": bool(marks.get("checked")),
                "strategy": combined["strategy"],
                "markedSegments": len(refs),
                "scores": scores,
            }
        )
    return {
        "roofs": rows,
        "totals": {
            variant: summary(s for r in rows for s in r["scores"][variant].values())
            for variant in ("saved", "model", "combined")
        },
    }


def city_rows():
    city = Path(__file__).parent / "tests/fixtures/scene-roof-network"
    rows = []
    for file in sorted(city.glob("*.json")):
        fixture = read(file)
        scene, obj = fixture["scene"], fixture["object"]
        crop = file.with_suffix(".png")
        if hashlib.sha256(crop.read_bytes()).hexdigest() != scene["image_sha256"]:
            raise ValueError("Melbourne source crop changed")
        matrix, _ = network.grid(scene)
        inv = np.linalg.inv(matrix[:2])
        frame = np.vstack((inv, -matrix[-1] @ inv))
        with Image.open(crop) as photo:
            raw = fold_retrace.scene_prediction(scene, obj, photo, specialist=False)
            base = network.machine_lines(obj, matrix)
            combined = (
                compose(scene, obj, photo, raw) if raw else {"strategy": "geometry", "lines": base}
            )
        ref = fixture["heightFolds"]
        proposals = {
            "saved": base,
            "model": raw["lines"] if raw else [],
            "combined": combined["lines"],
        }
        rows.append(
            {
                "case": fixture["case"],
                "use": fixture["use"],
                "heightSha256": fixture["heightSha256"],
                "strategy": combined["strategy"],
                "scores": {k: typed_lengths(lines, ref, frame) for k, lines in proposals.items()},
            }
        )
    return rows


def queue_rows(root):
    cases = []
    with (EXAMPLE / "review-queue.csv").open() as stream:
        inventory = [q for q in csv.DictReader(stream) if q["area"] == "Mooroolbark"]
    for row in inventory:
        directory = root / "scenes" / row["scene"]
        scene = read(directory / "latest.json")
        obj = next(o for o in scene["objects"] if o["id"] == row["roof_object"])
        photo = network.read_source(directory, scene)
        trace = fold_retrace.scene_prediction(scene, obj, photo, specialist=False)
        combined = (
            compose(scene, obj, photo, trace) if trace else {"strategy": "geometry", "added": 0}
        )
        cases.append(
            {
                "scene": scene["id"],
                "object": obj["id"],
                "address": row["address"],
                "signature": scene["model_signature"],
                "pixelToMeters": scene["pixel_to_meters"],
                "sourceSha256": scene["image_sha256"],
                "earlierLines": network.machine_lines(obj, network.grid(scene)[0]),
                "attachedBranches": combined["lines"][-combined["added"] :]
                if combined["added"]
                else [],
                "status": trace["status"] if trace else "excluded",
                "strategy": combined["strategy"],
                "added": combined["added"],
                "lines": trace["lines"] if trace else [],
                "visibleSeams": trace["visibleSeams"] if trace else [],
            }
        )
    return {
        "statuses": dict(Counter(r["status"] for r in cases)),
        "strategies": dict(Counter(r["strategy"] for r in cases)),
        "cases": cases,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=DOCS / "learned-folds")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    a = example(args.data, args.out)
    h = human_rows(args.data)
    q = queue_rows(args.data)
    atomic_json(
        args.out / "evaluation.json",
        {
            "example": a,
            "localHumanEdits": h,
            "flaggedMooroolbark": q,
            "melbourneHeightChecks": city_rows(),
        },
    )
    print(
        json.dumps(
            {
                "example": a["scores"],
                "human": h["totals"],
                "batch": q["statuses"],
                "strategies": q["strategies"],
            }
        )
    )


if __name__ == "__main__":
    main()
