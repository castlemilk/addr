"""Check a nominally level roof for the photographed junction of pitched wings."""

import hashlib
import json
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from shapely.affinity import scale
from shapely.errors import GEOSException

from .intersecting_pitch_evidence import corners, units
from .roof_shape_model import estimates

VERSION = "pitched-wing-routing-v1"
MODEL = Path(__file__).parent / "data/fold-model" / VERSION


def design(view):
    roof = scale(view.roof, view.g, view.g, origin=(0, 0))
    pts, axes, reflex, widths = corners(roof)
    inset = view.distance > 0.55
    if not inset.any():
        return None
    result = [
        roof.area,
        roof.area / roof.convex_hull.area,
        roof.length / np.sqrt(roof.area),
        len(pts),
        reflex.sum(),
    ]
    for span in (1, 2, 3):
        result.append(np.sum(reflex & (widths[:, 0] > span)))
    # Compare coherent seams across the two sides of a corner bisector. Each side
    # of a wing has its own orientation; a parapet usually follows an eave instead.
    for mask in (reflex, ~reflex):
        use = mask & (widths[:, 0] >= 0.75)
        scores = []
        if use.any():
            start = pts[use]
            for length in (2.0, 4.0):
                path = (
                    np.stack((start + axes[use] * 0.3, start + axes[use] * length), axis=1) / view.g
                )
                valid = (view.sample(view.distance, path, [0], 13)[:, :, 0] > 0.18).mean(1) > 0.7
                if valid.any():
                    scores.extend(view.profiles(path[valid])[:, [2, 3, 5, 6, 8]].tolist())
        s = np.asarray(scores).reshape(-1, 5) if scores else np.zeros((1, 5))
        result.extend(np.quantile(s, [0.5, 0.85], axis=0).ravel())
    # Continuous tile courses rotate with the roof planes. Texture and broad plane
    # contrast are measured away from the eaves so their cast shadows cannot vote.
    gray = view.gray.astype(np.float32)
    for radius in (0.18, 0.65, 1.25):
        smooth = cv2.GaussianBlur(gray, (0, 0), radius / view.g)
        result.extend(np.percentile(abs(smooth - gray)[inset], [35, 65, 85]))
    if len(view.segments):
        paths = view.segments
        delta = paths[:, 1] - paths[:, 0]
        size = np.linalg.norm(delta, axis=1) * view.g
        region = (view.sample(view.distance, paths, [0], 9)[:, :, 0] > 0.50).mean(1) > 0.7
        u = units(delta)
        phi = np.arctan2(u[:, 1], u[:, 0]) - view.axis
        off_axis = abs(np.sin(2 * phi))
        for mask in (off_axis > 0.6, off_axis <= 0.6):
            s = size[region & mask]
            result.extend([s.max(initial=0), np.sum(s) / np.sqrt(roof.area), np.sum(s >= 2.4)])
    else:
        result.extend([0] * 6)
    return np.r_[result, view.relief_features()]


@cache
def registered():
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    path = MODEL.with_suffix(".npz")
    if (
        card["version"] != VERSION
        or hashlib.sha256(path.read_bytes()).hexdigest() != card["sha256"]
    ):
        raise ValueError("Unregistered pitched-wing weights")
    with np.load(path, allow_pickle=False) as f:
        return card, dict(f)


def probability(views):
    x = [a for v in views if (a := design(v)) is not None]
    if not x:
        return 0.0
    _, weights = registered()
    return float(np.mean(estimates(x, weights)))


def revise(graph, photo, roof, g, views):
    from . import wing_junction_lines
    from .intersecting_pitch_valleys import allowed
    from .scene_roof_network import seed_lines

    form = graph.get("roofForm", {})
    if (
        form.get("family") != "low-slope"
        or graph.get("lines")
        or graph.get("roofAttachments")
        or graph.get("terraceModel", {}).get("singleSurface")
        or not allowed(graph, roof, g)
    ):
        return graph
    _, _, recesses, sides = corners(scale(roof, g, g, origin=(0, 0)))
    if not np.any(recesses & (sides[:, 0] > 0.9)):
        return graph
    score = probability(views)
    card, _ = registered()
    if score < card["inspectCut"]:
        return graph
    # Rebuild the structural prior from the pixels. Never open saved roof line
    # annotations, including on sites where a human has already traced this roof.
    try:
        lines, _, _ = seed_lines(photo, roof, g)
        result = wing_junction_lines.refine(photo, roof, g, views, lines, score >= card["cut"])
    except (GEOSException, ArithmeticError):
        return graph
    if result is None:
        return graph
    folds, hubs = result
    from .roof_form_router import envelope_ok

    revised = {
        **graph,
        "lines": folds,
        "apexes": [],
        "roofFaces": [],
        "faceAudit": {"status": "needs review", "openFolds": len(folds), "uncertainBoundaries": 0},
        "status": "partial_trace",
        "layout": "Intersecting pitched wings",
        "wingJunctionRouting": {
            "version": VERSION,
            "weightsSha256": card["sha256"],
            "score": round(score, 4),
            "junctions": hubs,
            "previousFamily": form["family"],
        },
        "roofForm": {**form, "family": "pitched", "branch": "photographed wing junctions"},
    }
    return revised if envelope_ok(revised, roof, g) else graph
