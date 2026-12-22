"""Identify where a known historical roof loses folds. This is a development diagnostic."""

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from shapely.affinity import affine_transform
from shapely.geometry import Polygon, shape

from ...scene_experiment import digest
from . import reviews, structure
from .pilot_line_replay import OUT, freeze, read


def trace_variant(photo, eave, gsd, original_eave, optical, pixel_offset, frame):
    fit = structure.propose_roof
    stats = {}

    def instrument(exterior, *args, **kwargs):
        if original_eave:
            exterior = list(eave.exterior.coords)[:-1]
            kwargs["holes"] = [list(h.coords)[:-1] for h in eave.interiors]
        kwargs["optical_guidance"] = optical
        result = fit(exterior, *args, **kwargs)
        stats.update(
            support_vertices=len(exterior),
            model_family=result["roof_type"],
            model_faces=len(result["parts"]),
            model_lines=dict(
                Counter(e["kind"] for e in result["lines"] if e["kind"] in reviews.KINDS)
            ),
        )
        return result

    # Observe the frozen extractor in this offline process while varying only the two specified inputs.
    with patch.object(structure, "propose_roof", instrument):
        result = structure.from_image(eave, photo, gsd)
    lines = []
    for feat in result["features"]:
        if feat["kind"] in reviews.KINDS:
            xy = np.asarray(shape(feat["geometry"]).coords)
            px = xy * [1 / gsd, -1 / gsd] + pixel_offset
            lines.append([(np.c_[px, np.ones(len(px))] @ frame).tolist(), feat["kind"]])
    return {**stats, "returned_lines": lines}


def run(root, replay, reference, out):
    historical = read(replay / "results.json")
    index = read(replay / "predictions.json")
    path = replay / "predictions" / (reference + ".json")
    if (
        digest(replay / "predictions.json") != historical["predictions_sha256"]
        or digest(path) != index["rows"][reference]
    ):
        raise ValueError("Historical predictions changed")
    archived = read(path)
    source = root / Path(archived["archive"]).parents[1] / (archived["image_sha256"] + ".png")
    if digest(source) != archived["image_sha256"]:
        raise ValueError("Source aerial changed")
    settings = [
        {
            "name": f"{name} eave, {label}",
            "original": name == "original",
            "optical": label == "optical",
        }
        for name in ("simplified", "original")
        for label in ("optical", "no optical")
    ]
    protocol = {
        "scope": "One known development failure. No promotion or blind claim.",
        "prediction_sha256": digest(path),
        "variants": settings,
    }
    freeze(out / "protocol.json", protocol)
    with Image.open(source) as im:
        photo = im.convert("RGB").crop(archived["crop_box_xyxy"])
    x0, y0 = archived["crop_box_xyxy"][:2]
    gsd = archived["gsd_m"]
    offset = np.asarray([x0 + photo.width / 2, y0 + photo.height / 2])
    ring = archived["eave"]
    eave = affine_transform(
        Polygon(ring["ring"], ring.get("holes", [])),
        [gsd, 0, 0, -gsd, -offset[0] * gsd, offset[1] * gsd],
    )
    predictions = [
        {
            "setting": v["name"],
            **trace_variant(
                photo,
                eave,
                gsd,
                v["original"],
                v["optical"],
                offset,
                np.asarray(archived["pixel_to_meters"]),
            ),
        }
        for v in settings
    ]
    freeze(out / "proposals.json", predictions)
    # First freeze all four trials, then open the already-scored human edit.
    with closing(
        sqlite3.connect(
            (root / "data/reviews/eyes/eyes.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        stored = db.execute(
            'SELECT payload FROM "references" WHERE ref_id=?', (reference,)
        ).fetchone()
    human_sha = next(
        r["reference_payload_sha256"] for r in historical["rows"] if r["reference"] == reference
    )
    if not stored or hashlib.sha256(stored[0].encode()).hexdigest() != human_sha:
        raise ValueError("Historical human edit changed")
    human = json.loads(stored[0])
    if human["image_sha256"] != archived["image_sha256"]:
        raise ValueError("Image and human annotation differ")
    scored = []
    for trial in predictions:
        by_kind = {}
        for kind in reviews.KINDS:
            expected = [
                np.asarray([e["a_xy_m"], e["b_xy_m"]]) for e in human["edges"] if e["kind"] == kind
            ]
            proposed = [np.asarray(xy) for xy, label in trial["returned_lines"] if label == kind]
            by_kind[kind] = dict(
                marked=len(expected),
                proposed=len(proposed),
                matched=reviews.unique_line_matches(expected, proposed),
            )
        scored.append(
            {k: v for k, v in trial.items() if k != "returned_lines"} | {"by_kind": by_kind}
        )
    report = {
        "scope": protocol["scope"],
        "original_eave_vertices": len(ring["ring"]),
        "rows": scored,
    }
    freeze(out / "results.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--historical", type=Path, default=OUT)
    parser.add_argument("--reference", default="1e053ec59963dc6a")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.historical, args.reference, args.out)))
