"""Draw additional valleys where an observed seam and the trained roof evidence agree."""

import hashlib
import io
import json
from functools import lru_cache

import numpy as np
from shapely.geometry import LineString

from . import direct_valley_inference as direct
from . import fold_retrace as optical
from . import fold_valleys, valley_branches
from . import ridge_crossings as parent
from .direct_valleys import roof_chip

VERSION = "direct-roof-valleys-v13"
REGISTRATION = parent.REGISTRATION.with_name("direct-roof-valleys-v13.json")
FEATURES = (
    *optical.FEATURES,
    "optical_ridge",
    "optical_hip",
    "optical_valley",
    "valley_specialist",
    "roof_step",
    "valley_centre",
    "valley_shaft",
    "weaker_shaft",
    "valley_direction",
    "valley_tips",
    "return_alignment",
    "eave_extension_m",
)


def observations(photo, roof, g):
    pts, rgb = optical.extract(photo, roof, g)
    if not len(pts):
        return pts, np.empty((0, len(FEATURES)), np.float32)
    base = optical.probabilities(rgb, optical._checkpoint()[0])
    context = fold_valleys.features(photo, roof, g, pts, rgb)
    specialist = optical.probabilities(context, fold_valleys.checkpoint()[0])
    chip, origin, step = roof_chip(photo, roof, g)
    heat = direct.fields(chip, direct.deployed()[0])
    corners = direct.receivers(roof, g)
    lines, indices, alignment, movements = [], [], [], []
    for i, p in enumerate(pts):
        target = direct.bound_line(p, roof, g, corners)
        if target is None:
            continue
        lines.append(target)
        indices.append(i)
        delta = target[1] - target[0]
        axis = delta / np.linalg.norm(delta)
        alignment.append(
            max(
                (
                    max(0, direction @ inner) * np.exp(-np.linalg.norm(end - corner) * g / 1.0)
                    for corner, inner in corners
                    for end, direction in ((target[0], axis), (target[1], -axis))
                ),
                default=0,
            )
        )
        movements.append(max(np.linalg.norm(target - p, axis=1)) * g)
    if not lines:
        return np.empty((0, 2, 2)), np.empty((0, len(FEATURES)), np.float32)
    lines = np.asarray(lines)
    xy = ((lines - origin) / step - 0.5) / 2
    sample = xy[:, :1] + np.linspace(0.12, 0.88, 9)[None, :, None] * (xy[:, 1:] - xy[:, :1])
    _, axes, _ = optical._directions(xy)
    ux, uy = axes.T
    orientation = (
        direct.sample(heat[3], sample) * (ux**2 - uy**2)[:, None]
        + direct.sample(heat[4], sample) * (2 * ux * uy)[:, None]
    )
    shaft = direct.sample(heat[1], sample)
    return lines, np.column_stack(
        (
            rgb[indices],
            base[indices, 1:],
            specialist[indices, 1:],
            direct.sample(heat[0], sample[:, 2:-2]).max(1),
            shaft.mean(1),
            np.quantile(shaft, 0.2, axis=1),
            orientation.mean(1),
            direct.sample(heat[2], xy).mean(1),
            alignment,
            movements,
        )
    ).astype(np.float32)


def conflict(line, existing, g):
    # A valley may terminate on a through-ridge. It cannot cut through a fold or
    # duplicate its visible span under another class.
    path = LineString(line)
    for other in existing:
        if direct.duplicate(line, other, g):
            return True
        meet = path.intersection(LineString(other))
        if meet.geom_type == "Point" and not meet.is_empty:
            if (
                min(path.boundary.distance(meet), LineString(other).boundary.distance(meet)) * g
                > 0.45
            ):
                return True
    return False


def additions(lines, scores, layer, g, threshold, limit):
    occupied = [np.asarray(r["points"], float) for r in layer["lines"]]
    added = []
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] < threshold or len(added) == limit:
            break
        p = lines[i].round(4)
        if conflict(p, occupied, g):
            continue
        added.append(
            dict(
                id=f"seam-valley-{i + 1}",
                kind="valley",
                source="opticalValleyNet",
                points=p.tolist(),
                score=round(float(scores[i]), 6),
            )
        )
        occupied.append(p)
    return added


def source_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=2)
def registered(raw, parent_raw):
    card = json.loads(raw)
    if (
        card["version"] != VERSION
        or card["features"] != list(FEATURES)
        or card["parentRegistrationSha256"] != hashlib.sha256(parent_raw).hexdigest()
        or not 0 < card["review"] <= card["automatic"] <= 1.01
    ):
        raise ValueError("Valley head does not match the registered roof model")
    expected = card["inputs"]
    if any(
        source_hash(path) != expected[path.name]
        for path in (optical.WEIGHTS, fold_valleys.WEIGHTS, direct.REGISTRATION)
    ):
        raise ValueError("Valley evidence weights changed")
    weights = REGISTRATION.with_name(card["weightsFile"]).read_bytes()
    if hashlib.sha256(weights).hexdigest() != card["checkpointSha256"]:
        raise ValueError("Valley head checksum differs from registration")
    with np.load(io.BytesIO(weights), allow_pickle=False) as archive:
        return card, dict(archive)


def drawing(base, lines, scores, g, card):
    auto = additions(lines, scores, base, g, card["automatic"], card["automaticLimit"])
    review = base["reviewCrests"]
    # A denser drawing can contain an intersecting hip, so validate against its own folds.
    extra = additions(lines, scores, review, g, card["review"], card["reviewLimit"])
    result = dict(
        base,
        version=VERSION,
        checkpointSha256=card["checkpointSha256"],
        lines=base["lines"] + auto,
        reviewCrests=dict(review, lines=review["lines"] + extra),
    )
    if result["lines"] or result["apexes"]:
        result["status"] = "predicted"
    return result


def predict(photo, roof, g):
    card, weights = registered(REGISTRATION.read_bytes(), parent.REGISTRATION.read_bytes())
    base = parent.predict(photo, roof, g)
    lines, features = observations(photo, roof, g)
    scores = valley_branches.probabilities(features, weights) if len(lines) else np.empty(0)
    return drawing(base, lines, scores, g, card)
