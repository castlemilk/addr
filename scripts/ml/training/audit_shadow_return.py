"""Reproduce the inspection of the Lugano return in map and photo coordinates.

This is a post-training case study. Its labels never participate in inference.
"""

import gzip
import json
from unittest.mock import patch

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import roof_shadow_planes as model
from . import evaluate_shadow_planes as study
from .validate_valley_geographies import digest, read, write
from .valley_span_metrics import measure


def run():
    row = next(r for r in study.old.splits()["prior400"] if r["id"].startswith("ID_ADB2ACE6-"))
    with gzip.open(study.old.OUT / "cases.jsonl.gz") as f:
        c = next(q for q in map(json.loads, f) if q["id"] == row["id"])
    photo = study.image(row)
    chain = study.old
    b, roof, g = chain.old.old.old.source("fresh", row, photo)
    for stage in [
        chain.old.old.old.model,
        chain.old.old.model,
        chain.old.model,
        chain.model,
        chain.roles,
    ]:
        b = stage.revise(b, photo, roof, g)
    assert study.compact(b) == read(chain.FROZEN / (row["id"] + ".json"))["after"]
    offset = np.asarray(b["planeIntersections"]["alignment"]["offset"])
    evidence = model.core
    with patch.object(evidence, "shadow_return", return_value=None):
        planes_only = model.revise(b, photo, roof, g)

    def raw(rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return np.repeat(gray[:, :, None], 3, axis=2).astype("f4")

    original = evidence.shadow_return

    def raw_edge(*args):
        with patch.object(evidence, "enhanced", raw):
            return original(*args)

    with patch.object(evidence, "shadow_return", raw_edge):
        raw_edge_fit = model.revise(b, photo, roof, g)
    end = model.revise(b, photo, roof, g)

    def metric(graph):
        lines = model.planes.base.previous(graph)
        paths = study.judge.metric_lines(lines, g)
        ref = np.asarray(c["reference"]) * g
        score = measure(ref.tolist(), paths)
        overlay = graph.get("shadowPlanes") or {}
        key = overlay.get("correction")
        active = Polygon(graph["eaveKeypoints"]["ring"]) if key else roof
        faces = [Polygon(v["ring"], v["holes"]) for v in graph["roofFaces"]]
        for q in model.planes.hard_edges(graph):
            if key:
                assert active.buffer(1e-4).covers(model.LineString(q["points"]))
        return dict(
            matches=len(score["matches"]),
            misses=score["marked"] - len(score["matches"]),
            false=score["drawn"] - len(score["matches"]),
            coveredM=round(score["coveredM"], 4),
            markedM=round(score["markedM"], 4),
            areaM2=round(active.area * g * g, 4),
            faces=len(faces),
            areaGapM2=round((sum(t.area for t in faces) - active.area) * g * g, 6),
            assessment=key,
            lines=paths,
        )

    result = {
        name: metric(graph)
        for name, graph in [
            ("baseline", b),
            ("planesOnly", planes_only),
            ("rawEdge", raw_edge_fit),
            ("full", end),
        ]
    }
    assert result["full"]["areaGapM2"] == 0
    write(
        study.OUT / "lugano-check.json",
        dict(
            id=row["id"],
            photo=row["image"]["sha256"],
            model=digest(model.MODEL.with_suffix(".json")),
            offset=offset.tolist(),
            results=result,
        ),
    )
    for k, v in result.items():
        print(k, v["matches"], v["false"], v["coveredM"], v["areaM2"], v["faces"], v["areaGapM2"])


if __name__ == "__main__":
    run()
