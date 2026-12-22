"""Resolve two valley detections that agree along a wing but disagree on centre and length."""

import hashlib
import json
from functools import lru_cache

import numpy as np
from shapely.geometry import LineString, Point

from . import roof_line_continuity as continuity
from . import roof_valley_network as optical

REGISTRATION = optical.REGISTRATION.with_name("roof-valley-span-v13.json")


def align(frame, short, long, other):
    a = np.asarray(short["points"], float)
    b = np.asarray(long["points"], float)
    u, length = continuity.unit(a)
    v, prior = continuity.unit(b)
    if (
        not 0.30 <= length / prior <= 0.85
        or length * frame.g < 1.5
        or abs(u @ v) < np.cos(np.deg2rad(8))
    ):
        return None
    lo, hi = np.sort((b - a[0]) @ u)
    if min(length, hi) - max(0, lo) < 0.82 * length:
        return None
    band = continuity.overlap(a, b, frame.g, max_gap=1.05)
    if band is None or continuity.separated(frame, band, other, "valley"):
        return None
    # Compare the original pixels on the shared interval; a second visible trough
    # and a physical step have already vetoed a merge above.
    on, off = band[:2]
    native, prior = optical.valley_branches._alignment(
        np.stack([on[[0, -1]], off[[0, -1]]]), frame.observed, frame.g
    )
    difference = native - prior
    if difference < 0.0:
        return None
    reach = min(3 / frame.g, length)
    ends = (
        a[0]
        + np.array([max(-reach, min(lo, 0)), min(length + reach, max(hi, length))])[:, None] * u
    )
    p = optical.direct.bound_line(ends, frame.roof, frame.g)
    if p is None or continuity.unit(p)[1] < 1.22 * length:
        return None
    # A new axis may meet a branch at a tip. End exactly on that junction.
    for row in other:
        segment = LineString(row["points"])
        hit = LineString(p).intersection(segment)
        if hit.geom_type != "Point" or hit.is_empty:
            continue
        ext = np.linalg.norm(p - np.asarray(hit.coords[0]), axis=1) * frame.g
        i = int(np.argmin(ext))
        if ext[i] <= 0.45:
            p[i] = hit.coords[0]
    if optical.conflict(p, [np.asarray(r["points"]) for r in other], frame.g):
        return None
    # A line ending at an existing summit or a well-localised T cannot jump to a
    # different facet across that junction.
    for endpoint in b:
        tip = Point(endpoint)
        if any(LineString(r["points"]).distance(tip) * frame.g <= 0.20 for r in other):
            if np.linalg.norm(p - endpoint, axis=1).min() * frame.g > 0.45:
                return None
    return p, difference


def resolve(frame, layer, margin, *, defer_from=None):
    rows = list(layer["lines"])
    removed = set()
    edited = []
    deferred = []
    floor = margin if defer_from is None else defer_from
    for i, short in enumerate(rows):
        if short.get("source") != "opticalValleyNet":
            continue
        options = []
        for j, long in enumerate(rows):
            if long["kind"] != "valley" or long.get("source") != "directValleyNet":
                continue
            other = [r for k, r in enumerate(rows) if k not in (i, j) and k not in removed]
            result = align(frame, short, long, other)
            if result is not None and result[1] >= floor:
                options.append((j, *result))
        # Two plausible parallel troughs need their own evidence.
        if len(options) != 1:
            continue
        j, p, advantage = options[0]
        long = rows[j]
        if any(
            np.linalg.norm(np.asarray(ap["point"]) - b) * frame.g < 0.4
            and np.linalg.norm(p - np.asarray(ap["point"]), axis=1).min() * frame.g > 0.45
            for ap in layer.get("apexes", [])
            for b in long["points"]
        ):
            continue
        removed.add(i)
        if advantage < margin:
            deferred.append(dict(line=long["id"], seam=short["id"]))
            continue
        rows[j] = {
            **long,
            "points": p.round(4).tolist(),
            "source": "opticalValleyAlignment",
            "seamId": short["id"],
        }
        edited.append(dict(line=long["id"], seam=short["id"]))
    return (
        dict(
            layer,
            lines=[r for k, r in enumerate(rows) if k not in removed],
            valleyAlignments=edited,
            pendingValleyAlignments=deferred,
        )
        if removed
        else layer
    )


def refine(native, photo, roof, g, margin, review_margin):
    if not any(
        r.get("source") == "opticalValleyNet"
        for tier in (native, native["reviewCrests"])
        for r in tier["lines"]
    ):
        return native
    frame = optical.parent.Aerial(photo, roof, g)
    if not frame.usable:
        return native
    auto = resolve(frame, native, margin, defer_from=review_margin)
    review = resolve(frame, native["reviewCrests"], review_margin)
    return {**auto, "reviewCrests": review}


@lru_cache(maxsize=2)
def registered(raw, parent_raw):
    card = json.loads(raw)
    if (
        card["parentRegistrationSha256"] != hashlib.sha256(parent_raw).hexdigest()
        or not 0 <= card["reviewMargin"] <= card["margin"] <= 1.01
    ):
        raise ValueError("Valley span policy differs from its evidence head")
    return card


def drawings(photo, roof, g):
    parent_raw = optical.REGISTRATION.read_bytes()
    raw = REGISTRATION.read_bytes()
    policy = registered(raw, parent_raw)
    head, w = optical.registered(parent_raw, optical.parent.REGISTRATION.read_bytes())
    prior = optical.parent.predict(photo, roof, g)
    lines, x = optical.observations(photo, roof, g)
    scores = optical.valley_branches.probabilities(x, w) if len(lines) else np.empty(0)
    native = optical.drawing(prior, lines, scores, g, head)
    out = refine(native, photo, roof, g, policy["margin"], policy["reviewMargin"])
    return prior, {**out, "checkpointSha256": hashlib.sha256(raw).hexdigest()}


def predict(photo, roof, g):
    return drawings(photo, roof, g)[1]
