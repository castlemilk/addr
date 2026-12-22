"""Verify additional crease spans against their endpoints and a registered second capture."""

import hashlib
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Point

from . import roof_line_field as field

VERSION = "confirmed-roof-lines-v1"
CARD = field.CARD.with_name(VERSION + ".json")


def settings():
    card = json.loads(CARD.read_bytes())
    if (
        card["version"] != VERSION
        or hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != card["engine"]
        or hashlib.sha256(field.CARD.read_bytes()).hexdigest() != card["parent"]
    ):
        raise ValueError("The confirmed roof-line model differs from its calibration")
    return card["thresholds"]


def evidence(roof, g, prior, wide, other):
    anchors = np.array([p for line in prior for p in line["points"]]).reshape(-1, 2)
    result = []
    for line in wide:
        p = np.array(line["points"])
        nearest = [pt.distance(roof.boundary) * g for pt in map(Point, p)]
        if len(anchors):
            nearest = np.minimum(nearest, np.linalg.norm(p[:, None] - anchors, axis=2).min(1) * g)
        single = line["score"] if max(nearest) <= 0.70 else 0.0
        q = np.array([v["points"] for v in other if v["kind"] == line["kind"]]).reshape(-1, 2, 2)
        score = 0.0
        if len(q):
            # The second photo must place the same role at both ends and support its axis.
            v = p[1] - p[0]
            u = q[:, 1] - q[:, 0]
            cosine = np.abs(u @ v) / np.maximum(1e-8, np.linalg.norm(u, axis=1) * np.linalg.norm(v))
            gap = (
                np.minimum(
                    np.linalg.norm(q - p, axis=2).max(1), np.linalg.norm(q - p[::-1], axis=2).max(1)
                )
                * g
            )
            strength = np.array([v["score"] for v in other if v["kind"] == line["kind"]])
            good = (gap <= 0.75) & (cosine >= np.cos(np.deg2rad(9)))
            if good.any():
                score = min(line["score"], float(strength[good].max()))
        result.append(dict(**line, anchorScore=single, pairedScore=score))
    return result


def select(observations, thresholds):
    return [
        r
        for r in observations
        if r["anchorScore"] >= thresholds[r["kind"]]["anchor"]
        or r["pairedScore"] >= thresholds[r["kind"]]["paired"]
    ]


def check(photo, views, roof, g, prior, wide):
    if not wide:
        return []
    pool = []
    if views:
        field.additions(views[0], roof, g, prior, audit=pool)
    return select(evidence(roof, g, prior, wide, pool), settings())
