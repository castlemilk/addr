"""Fit display-only roofs to registered aerial outlines missing 3D planes.

Use the same photograph, metric frame, height prior and geometry checks as
scene_house. Never publish a scene, change a review or use edited outlines for
automatic inference. The address API validates each result against its source.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.errors import GEOSException

from .scene_roof import propose_roof

DIRECTORY = Path("data/roof-review-loop/address-surfaces-v1")
REGISTER = Path("data/property-register/mooroolbark/current.sqlite")
FORMAT = "address-surface-v1"
IDENTIFIER = re.compile(r"[a-zA-Z0-9_-]{1,100}")
SHA = re.compile(r"[a-f0-9]{64}")


def candidates(root: Path, address: int | None):
    with closing(
        sqlite3.connect((root / REGISTER).resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.row_factory = sqlite3.Row
        return db.execute(
            """SELECT DISTINCT a.scene,a.object_id,i.image_sha,i.signature
            FROM local_link l JOIN coverage c ON l.pfi=c.pfi
            JOIN aerial a ON c.aerial_id=a.id JOIN imagery i ON a.scene=i.scene
            LEFT JOIN roof_graph g ON g.roof=a.id
            WHERE c.address_result='both_sources' AND a.complete AND g.roof IS NULL
            AND (? IS NULL OR l.local_id=?) ORDER BY a.scene,a.object_id""",
            (address, address),
        ).fetchall()


def read_source(root: Path, row):
    if not (
        IDENTIFIER.fullmatch(row["scene"])
        and IDENTIFIER.fullmatch(row["object_id"])
        and SHA.fullmatch(row["image_sha"])
        and SHA.fullmatch(row["signature"])
    ):
        raise ValueError("Invalid source identity")
    folder = root / "data/scenes" / row["scene"]
    model = json.loads((folder / "latest.json").read_bytes())
    if (model["id"], model["model_signature"], model["image_sha256"]) != (
        row["scene"],
        row["signature"],
        row["image_sha"],
    ):
        return None
    obj = next((o for o in model["objects"] if o["id"] == row["object_id"]), None)
    if (
        not obj
        or obj["kind"] != "building"
        or obj["status"] != "candidate"
        or obj.get("source") != "sam3-text-onnx"
        or obj.get("structure_kind") == "shade-sail"
        or obj.get("clipped_by_frame")
        or obj.get("visibility", "full") != "full"
        or obj.get("roof_annotation")
        or obj.get("roof_parts")
        or obj.get("geometry_reviewed")
        or obj.get("review_issues")
        or obj.get("roof_line_edits")
        or obj.get("roof_feedback")
        or not 0 < obj["model"]["height_m"] <= 150
        or len(obj["ring"]) < 3
        or any(
            not (0.5 < x < model["image_width"] - 0.5 and 0.5 < y < model["image_height"] - 0.5)
            for x, y in obj["ring"]
        )
    ):
        return None
    revision = 0
    if (folder / "review.json").exists():
        review = json.loads((folder / "review.json").read_bytes())
        saved = next((o for o in review["objects"] if o["id"] == obj["id"]), None)
        if not saved or review["model_signature"] != model["model_signature"]:
            return None
        if any(
            saved.get(k) != obj.get(k)
            for k in (
                "ring",
                "kind",
                "status",
                "structure_kind",
                "geometry_reviewed",
                "visibility",
                "clipped_by_frame",
            )
        ) or (saved.get("holes") or []) != (obj.get("holes") or []):
            return None
        if (
            saved.get("review_issues")
            or saved.get("roof_annotation")
            or saved.get("roof_parts")
            or saved.get("roof_line_edits")
            or saved.get("roof_feedback")
            or saved["model"]["height_m"] != obj["model"]["height_m"]
        ):
            return None
        revision = review["revision"]
        if type(revision) is not int or revision < 0:
            raise ValueError("Invalid review revision")
    frame = np.array(model["pixel_to_meters"], dtype=float)
    if (
        frame.shape != (3, 2)
        or not np.isfinite(frame).all()
        or math.isclose(np.linalg.det(frame[:2, :]), 0, abs_tol=1e-10)
    ):
        raise ValueError("Invalid image transform")
    data = (folder / (model["image_sha256"] + ".png")).read_bytes()
    if hashlib.sha256(data).hexdigest() != model["image_sha256"]:
        raise ValueError("Source photo changed")
    image = Image.open(io.BytesIO(data)).convert("RGB")
    if image.size != (model["image_width"], model["image_height"]):
        raise ValueError("Source image dimensions changed")
    return model, obj, revision, image


def passed(result):
    audit = result["audit"]
    return audit["passed"] is True and (
        result["annotation"]["roof_type"] == "flat"
        or audit.get("drainage", {}).get("passed") is True
    )


def build(root: Path, row):
    source = read_source(root, row)
    if not source:
        return "withheld"
    model, obj, revision, image = source
    binding = dict(
        format=FORMAT,
        scene=model["id"],
        signature=model["model_signature"],
        imageSha=model["image_sha256"],
        objectId=obj["id"],
        revision=revision,
        ring=obj["ring"],
        holes=obj.get("holes") or [],
        eave=obj["model"]["height_m"],
    )
    folder = root / DIRECTORY / model["id"] / model["model_signature"]
    target = folder / f"{obj['id']}-{revision}.json"
    if target.is_file():
        cached = json.loads(target.read_bytes())
        if cached["binding"] == binding and passed(cached):
            return "reused"
        raise ValueError("Refusing to replace an existing result with a different source")

    def project(ring):
        return (np.c_[ring, np.ones(len(ring))] @ model["pixel_to_meters"]).tolist()

    result = propose_roof(
        project(obj["ring"]),
        binding["eave"],
        2.0,
        "auto",
        image=image,
        meters_to_pixel=model["meters_to_pixel"],
        holes=[project(h) for h in binding["holes"]],
    )
    if not passed(result):
        return "failed_checks"
    payload = dict(
        binding=binding,
        audit=result["audit"],
        annotation=result["annotation"],
        uncertain=bool(result.get("form_uncertain", True)),
        note=result["note"],
    )
    blob = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, mode="w", delete=False) as f:
        f.write(blob)
    # Another worker may have finished this address while the fit was running.
    # A hard link publishes the complete blob without replacing that result.
    try:
        target.hardlink_to(f.name)
    except FileExistsError:
        cached = json.loads(target.read_bytes())
        if cached["binding"] == binding and passed(cached):
            return "reused"
        raise ValueError("Conflicting display result") from None
    finally:
        Path(f.name).unlink()
    return "fitted"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", type=int, help="Limit to one local address ID")
    args = parser.parse_args()
    root = Path.cwd()
    counts = Counter()
    for row in candidates(root, args.address):
        try:
            status = build(root, row)
        except (ValueError, GEOSException, OSError, KeyError, TypeError) as error:
            status = "unresolved"
            print(row["scene"], row["object_id"], str(error), flush=True)
        counts[status] += 1
        print(row["scene"], row["object_id"], status, flush=True)
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
