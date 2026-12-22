"""Collect the actual valley calls the aerial pipeline makes on separate surveyed roofs."""

import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.errors import GEOSException
from shapely.geometry import Polygon

from .. import roof_cover_registration, roof_form_router
from .. import valley_plane_context as model
from .roof_cover_drawings import pitched_input
from .terrace_rim_learning import photographed
from .train_intersecting_pitches import splits
from .train_valley_plane_context import WORK
from .train_wing_valley_spans import survey_lines


def observe(row):
    cv2.setNumThreads(1)
    roof, g, photo, optics, views = photographed(row)
    frame = dict(g=g, photo=row["image"]["sha256"], **row["eave"])

    def pitched():
        return roof_cover_registration.resolve(
            photo, roof, g, pitched_input(frame, photo, roof), optics=optics
        )

    graph = roof_form_router.draw(
        photo,
        roof,
        g,
        pitched,
        optics=optics,
        include_wing_spans="colour-spans",
        source_photo=row["image"]["sha256"],
    )
    valleys = [q for q in graph["lines"] if q["kind"] == "valley"]
    eligible = model.candidates(graph)
    positions = {q["id"]: i for i, q in enumerate(valleys)}
    x = []
    if eligible:
        keypoints = graph.get("eaveKeypoints", {})
        if keypoints.get("applied"):
            roof = Polygon(keypoints["ring"], keypoints.get("holes", []))
            views = [v.with_outline(roof) for v in views]
        x = (
            model.PlaneEvidence(roof, g, views)
            .features(np.array([q["points"] for q in eligible]) * g)
            .tolist()
        )
    return dict(
        id=row["id"],
        region=row["spatialGroup"],
        indices=[positions[q["id"]] for q in eligible],
        lines=[(np.array(q["points"]) * g).tolist() for q in valleys],
        x=x,
        ref=survey_lines(row, "valley").tolist(),
        source=row["image"]["sha256"],
    )


def collect():
    d = splits()
    for group in ("train", "calibration"):
        # Reserve examples with and without surveyed valleys in each split. Sampling is
        # deterministic and independent of the existing cache or the model's predictions.
        ranked = sorted(
            d[group], key=lambda r: hashlib.sha256(("planes/" + r["id"]).encode()).digest()
        )
        groups = [
            [r for r in ranked if bool(len(survey_lines(r, "valley"))) == positive]
            for positive in (True, False)
        ]
        rows = [row for sample in groups for row in sample[:100]]
        p = WORK / ("actual-" + group + ".jsonl.gz")
        staging = p.with_suffix(".tmp")
        with ProcessPoolExecutor(7) as pool, gzip.open(staging, "wt") as f:
            for i, r in enumerate(pool.map(record, rows, chunksize=1), 1):
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
                if i % 25 == 0:
                    print(group, i, flush=True)
        staging.replace(p)


def record(row):
    try:
        return observe(row)
    except GEOSException as exc:
        # Some historical meshes cannot be subdivided. Record the exact input and
        # failure separately so it cannot be counted as a correct empty drawing.
        return dict(
            id=row["id"], region=row["spatialGroup"], source=row["image"]["sha256"], error=str(exc)
        )


if __name__ == "__main__":
    collect()
