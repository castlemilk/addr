"""Bind the twelve local review observations to their previous model, aerial and candidate axes."""

import csv
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image, ImageDraw

from .. import scene_roof_network as scenes
from ..scene_training import atomic_json
from ..valley_trace_examples import font
from .evaluate_roof_crests import read
from .fresh_fold_roofs import REPORT
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import REPORT as PREVIOUS
from .prepare_parallel_folds import saved
from .report_valley_network import title

QUEUE = PREVIOUS / "next-human-checks.csv"
# These assessments describe native-photo evidence. They do not supply training classes.
ASSESSMENTS = {
    "b0fd95b3e1bbce6f": (
        "unclear",
        "The single diagonal passes close to the skylight. The endpoints and the centre of the cap are indistinct on this tile.",
    ),
    "2bcdf8d4cc0ca923": (
        "unclear",
        "One diagonal changes the roof tone. A sits above part of it and B extends beyond the roof corner into the lawn. The best full axis needs a new trace.",
    ),
    "39bfc15b4546fe2d": (
        "A",
        "A follows the diagonal from the junction to the outer corner. B is a shorter segment displaced onto the adjoining face.",
    ),
    "cc964ee8ad4a8292": (
        "A",
        "A follows the visible hip down to the projecting corner. B crosses the darker face near the junction.",
    ),
    "9122f6d4c3e21beb": (
        "A",
        "One long cap connects the two end hips. A spans both ends while B covers only the lower part and drifts across it.",
    ),
    "a6024cabb5311010": (
        "A",
        "A follows the break in tone from the left junction to the right hip junction. B stops on the dark face.",
    ),
    "4daa9dbb7d9d231f": (
        "A",
        "The tone boundary descends gently to the right-hand junction. B starts at the same point and cuts across the lighter face.",
    ),
    "dccdf00822e78b79": (
        "unclear",
        "A covers part of the pale central roof. B spans two transverse roof joins. The sheet metal gives too little contrast to locate a single continuous crest.",
    ),
    "b1c7509523582779": (
        "A",
        "A follows the visible diagonal to the recessed roof corner. B ends short on the face. A second view would help confirm the fold type.",
    ),
    "c5041514acd5e19a": (
        "B, endpoints uncertain",
        "B follows the long diagonal more closely. The aerial places the lower tip against the inside corner and leaves the upper junction indistinct.",
    ),
    "3f8330599b999067": (
        "unclear",
        "Both lines run along the junction of the tiled extension and a dark upright edge. The image cannot distinguish a hip, a ridge or flashing here.",
    ),
    "3b43f2ccc3a6977a": (
        "unclear",
        "Two visible edges bound a narrow diagonal strip. Both are plausible image features. Their hip and valley labels need independent height or angled evidence.",
    ),
}


def registered():
    controls = saved(PREVIOUS / "mooroolbark-changes.json.gz")["items"]
    archive = {(r["scene"], r["object"]): r for r in controls}
    rows = []
    with QUEUE.open(newline="") as f:
        for r in csv.DictReader(f):
            oid = r["object"]
            scene = parse_qs(urlsplit(r["open_drawing"]).query)["scene"][0]
            original = archive[scene, oid]
            path = Path("data/scenes") / scene
            snapshot = read(path / "latest.json")
            if (
                snapshot["image_sha256"] != r["source_photo_sha256"]
                or snapshot["model_signature"] != original["signature"]
            ):
                raise ValueError("Flagged-pair registration changed")
            check = next(
                p for p in original["review"]["pending"] if p["lines"] == [r["line_a"], r["line_b"]]
            )
            points = [json.loads(r[k + "_original_pixels"]) for k in ("a", "b")]
            choice, note = ASSESSMENTS[oid]
            rows.append(
                dict(
                    address=title(r["address"]),
                    scene=scene,
                    object=oid,
                    source=r["source_photo_sha256"],
                    kind=r["sample_group"],
                    kinds=check["kinds"],
                    lines=check["lines"],
                    points=points,
                    gapM=check["gapM"],
                    gsd=scenes.grid(snapshot)[1],
                    assessment=choice,
                    note=note,
                    originalLink=r["open_drawing"],
                )
            )
    if (
        len(rows) != 12
        or {r["object"] for r in rows} != ASSESSMENTS.keys()
        or len({r["source"] for r in rows}) != len(rows)
    ):
        raise ValueError("The twelve-case roster changed")
    return rows


def sheets(rows):
    for start in (0, 4, 8):
        sheet = Image.new("RGB", (1050, 1000), "#18241f")
        ink = ImageDraw.Draw(sheet)
        ink.text(
            (10, 6),
            "Original roof                         Candidate A · cyan                  Candidate B · gold",
            font=font(20, True),
            fill="white",
        )
        for ix, r in enumerate(rows[start : start + 4]):
            root = Path("data/scenes") / r["scene"]
            snap = read(root / "latest.json")
            img = scenes.read_source(root, snap)
            ring = np.asarray(next(o["ring"] for o in snap["objects"] if o["id"] == r["object"]))
            lines = np.array(r["points"])
            joint = lines.reshape(-1, 2)
            y = 42 + ix * 238
            ink.text(
                (10, y),
                r["address"] + "  ·  " + r["kind"] + "  ·  " + str(r["gapM"]) + " m",
                font=font(16, True),
                fill="#e2efe6",
            )
            for j in range(3):
                xy = ring if j == 0 else joint
                ext = np.ptp(xy, axis=0) * (1.1 if j == 0 else 1.52) + 8
                scale = min(339 / ext[0], 196 / ext[1])
                org = (xy.min(0) + xy.max(0)) / 2 - np.array([339, 196]) / (2 * scale)
                im = img.transform(
                    (339, 196),
                    Image.Transform.AFFINE,
                    (1 / scale, 0, org[0], 0, 1 / scale, org[1]),
                    Image.Resampling.BILINEAR,
                )
                if j:
                    pts = (lines[j - 1] - org) * scale
                    ImageDraw.Draw(im).line(
                        [tuple(p) for p in pts], fill=("#38ffdf", "#ffd06a")[j - 1], width=2
                    )
                sheet.paste(im, (10 + j * 347, y + 25))
        sheet.save(
            REPORT / f"review-pairs-{start + 1:02}-{start + 4:02}.jpg", quality=93, subsampling=0
        )


if __name__ == "__main__":
    REPORT.mkdir(parents=True, exist_ok=True)
    rs = registered()
    atomic_json(
        REPORT / "pair-reviews.json",
        dict(queue=digest(QUEUE), author="AI aerial review", humanLabels=0, roofs=rs),
    )
    sheets(rs)
