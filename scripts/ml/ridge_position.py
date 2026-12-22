"""Subpixel ridge positions from the native aerial and separately detected roof junctions."""

import numpy as np
import shapely
from shapely.geometry import LineString

from . import roof_crest_detail as parent
from . import roof_ridge_spans as wings

FEATURES = (
    "cap_offset",
    "plane_step_offset",
    "other_half_cap",
    "other_half_step",
    "junction_offset",
)
MAX_NORMAL_M = 0.82
MAX_ALONG_M = 1.25


def observations(photo, roof, g, lines, nodes):
    """Signed metre corrections in each ridge's own frame, equivariant to reversing either axis."""
    xy = np.array([r["points"] for r in lines], float).reshape(-1, 2, 2)
    if not len(xy):
        return None
    length, axis, normal = wings.directions(xy)
    gray, origin = wings.tone(photo, roof, g)
    off = np.linspace(-0.85, 0.85, 11)
    # Sample two disjoint stretches to distinguish a lateral offset from an incorrect bearing.
    t = np.stack([np.linspace(0.10, 0.44, 9), np.linspace(0.56, 0.90, 9)])
    stations = (
        xy[:, 0, None, None, :] + np.diff(xy, axis=1)[:, 0, None, None, :] * t[None, :, :, None]
    )
    grid = (
        stations[:, :, :, None, :]
        - origin
        + normal[:, None, None, None, :] * off[None, None, None, :, None] / g
    )
    a, b, c, d, e = [
        parent.valley.sample(gray, grid + normal[:, None, None, None, :] * dx / g)
        for dx in (-0.60, -0.24, 0, 0.24, 0.60)
    ]
    observations = []
    for field in (c - (b + d) / 2, (a - e) / 2):
        # A sustained step or ridge cap across the wing is stronger evidence than isolated tile texture.
        thirds = field.reshape(len(xy), 2, 3, 3, len(off)).mean(3)
        signed = thirds * np.sign(thirds.mean(2, keepdims=True))
        optical = np.maximum(0, signed.min(2)) - 0.007 * np.abs(off)
        best = optical.argmax(2)
        strength = np.take_along_axis(optical, best[:, :, None], axis=2)[:, :, 0] - optical[:, :, 5]
        observations.append(off[best] * np.clip(strength / 0.035, 0, 1))
    ends = np.zeros_like(xy)
    if len(nodes):
        trial = (nodes[None, None, :, :] - xy[:, :, None, :]) * g
        distance = np.linalg.norm(trial, axis=3)
        nearest = distance.argmin(2)
        d = distance.min(2)
        ends = np.take_along_axis(trial, nearest[:, :, None, None], axis=2)[:, :, 0]
        ends *= np.clip((1.65 - d) / 0.65, 0, 1)[:, :, None]
    transverse = np.einsum("ijk,ik->ij", ends, normal)
    along = np.einsum("ijk,ik->ij", ends, axis)
    cap, step = observations
    x = np.stack([cap, step, cap[:, ::-1], step[:, ::-1], transverse], axis=2)
    return xy, axis, normal, x, along


def move(roof, g, lines, data, weights, fraction):
    if data is None or fraction == 0:
        return lines
    xy, axis, normal, x, along = data
    a = np.clip(x @ weights[: len(FEATURES)], -MAX_NORMAL_M, MAX_NORMAL_M)
    b = np.clip(along * weights[-1], -MAX_ALONG_M, MAX_ALONG_M)
    changed = xy + fraction * (normal[:, None] * a[:, :, None] + axis[:, None] * b[:, :, None]) / g
    inside = shapely.covers(roof.buffer(1e-5 / g), shapely.linestrings(changed))
    out = []
    for i, row in enumerate(lines):
        p = changed[i]
        if not inside[i] or np.linalg.norm(p[1] - p[0]) * g < 1.25 or (p[1] - p[0]) @ axis[i] <= 0:
            # One end may lie exactly on a gable eave. Keep that observed end if only its
            # proposed displacement falls outside, and require the entire final span on roof.
            inside_end = shapely.covers(roof.buffer(1e-5 / g), shapely.points(p))
            p = np.where(inside_end[:, None], p, xy[i])
            if (
                np.linalg.norm(p[1] - p[0]) * g < 1.25
                or (p[1] - p[0]) @ axis[i] <= 0
                or not roof.buffer(1e-5 / g).covers(LineString(p))
            ):
                out.append(row)
                continue
        if np.linalg.norm(p - xy[i], axis=1).max() * g < 0.025:
            out.append(row)
        else:
            out.append(
                {**row, "points": p.round(4).tolist(), "positionSource": "nativeRidgePosition"}
            )
    return out


def prepare(photo, roof, g, base):
    rows = {
        r["id"]: r
        for drawing in (base, base["reviewCrests"])
        for r in drawing["lines"]
        if r["kind"] == "ridge"
    }
    ridges = list(rows.values())
    nodes = wings.interior_anchors(
        {**base, "lines": [r for r in base["lines"] if r["kind"] in ("valley", "hip")]}, roof, g
    )
    return ridges, observations(photo, roof, g, ridges, nodes)


def apply(photo, roof, g, base, weights, fraction, prepared=None):
    if not fraction:
        return base
    rows, data = prepared if prepared is not None else prepare(photo, roof, g, base)
    edited = {r["id"]: r for r in move(roof, g, rows, data, weights, fraction)}

    def layer(layer):
        return {
            **layer,
            "lines": [
                edited.get(r["id"], r) if r["kind"] == "ridge" else r for r in layer["lines"]
            ],
        }

    return {**layer(base), "reviewCrests": layer(base["reviewCrests"])}
