"""Fit one straight valley to the colour boundary of its two pitches and find its stops."""

import hashlib
import json
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from shapely import covers, distance, linestrings, points
from shapely.affinity import scale
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

from . import wing_valley_spans as wings
from .intersecting_pitch_evidence import units

STEM = Path(__file__).parent / "data/fold-model/wing-junction-choice-v1-crease"
EMPTY = np.empty((0, 2, 2))


def frame(view):
    lab = cv2.cvtColor(
        cv2.GaussianBlur(view.rgb, (0, 0), max(0.55, 0.095 / view.g)), cv2.COLOR_RGB2LAB
    )
    return lab.astype("f4"), view.g, view.origin * view.scale


def sample(reader, xy):
    im, g, origin = reader
    grid = (xy.reshape(-1, xy.shape[-2], 2) / g - origin).astype("f4")
    out = cv2.remap(im, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(*xy.shape[:-1], 3)


def contrasts(readers, paths):
    u = units(paths[:, 1] - paths[:, 0])
    n = u[:, ::-1] * [-1, 1]
    xy = paths[:, :1] + (paths[:, 1:] - paths[:, :1]) * np.linspace(0.07, 0.93, 27)[None, :, None]
    coords = (
        xy[:, :, None]
        + n[:, None, None] * np.array([-0.61, -0.34, -0.14, 0.14, 0.34, 0.61])[None, None, :, None]
    )
    features = []
    for r in readers:
        vals = sample(r, coords)
        centre = vals[:, :, 3] - vals[:, :, 2]
        inner = vals[:, :, 4] - vals[:, :, 1]
        flanks = (
            np.linalg.norm(vals[:, :, 1] - vals[:, :, 0], axis=2)
            + np.linalg.norm(vals[:, :, 5] - vals[:, :, 4], axis=2)
        ) / 2
        unit = units(np.median(inner, axis=1))
        sharp = (centre * unit[:, None]).sum(2)
        wide = (inner * unit[:, None]).sum(2)
        feature = np.column_stack(
            [
                np.median(sharp, 1),
                np.quantile(sharp, 0.28, axis=1),
                np.median(wide, 1),
                np.quantile(wide, 0.23, axis=1),
                np.median(sharp - 0.62 * flanks, 1),
                (sharp > 4).mean(1),
                (wide > 8).mean(1),
                np.minimum(np.median(sharp[:, :9], 1), np.median(sharp[:, -9:], 1)),
                np.linalg.norm(np.median(inner, 1)[:, 1:], axis=1),
            ]
        )
        features.append(feature)
    mean = np.mean(features, 0)
    low = np.min(features, 0)
    return np.column_stack([mean, low[:, [0, 1, 4, 7]]])


def axis_candidates(seed, readers):
    v = seed[1] - seed[0]
    length = np.linalg.norm(v)
    u = v / length
    n = u[::-1] * [-1, 1]
    angle, side = np.meshgrid(np.deg2rad(np.arange(-18, 19, 1.5)), np.arange(-0.66, 0.67, 0.11))
    a, s = angle.ravel(), side.ravel()
    d = np.cos(a[:, None]) * u + np.sin(a[:, None]) * n
    mid = seed.mean(0) + s[:, None] * n
    p = mid[:, None] + d[:, None] * (0.5 * length * np.array([-1, 1])[None, :, None])
    f = contrasts(readers, p)
    strength = 0.29 * f[:, 0] + 0.28 * f[:, 1] + 0.12 * f[:, 3] + 0.21 * f[:, 4] + 0.1 * f[:, 7]
    winners = [seed]
    for i in np.argsort(-strength, kind="stable"):
        if all(max(np.linalg.norm(p[i] - q, axis=1)) > 0.115 for q in winners):
            winners.append(p[i])
            if len(winners) == 7:
                break
    return np.asarray(winners)


def stop_choices(p, other, readers, shape):
    """Score changes at a junction along the continuation of one measured colour boundary."""
    length = np.linalg.norm(other - p)
    u = (other - p) / length
    n = u[::-1] * [-1, 1]
    reach = min(1.75, 0.34 * length + 0.30)
    t = np.arange(-reach, reach + 0.01, 0.095)
    t = np.unique(np.r_[t, 0.0])
    q = p + t[:, None] * u
    # Probe both surfaces before and beyond the possible stop.
    along = np.array([-0.50, -0.25, -0.12, 0.12, 0.28, 0.51])
    side = np.array([-0.32, 0.32])
    xy = q[:, None, None] + u * along[None, :, None, None] + n * side[None, None, :, None]
    feats = []
    for r in readers:
        vals = sample(r, xy)
        before = vals[:, :3].mean(1)
        after = vals[:, 3:].mean(1)
        jump = np.linalg.norm(before - after, axis=2)
        in_diff = np.linalg.norm(after[:, 0] - after[:, 1], axis=1)
        out_diff = np.linalg.norm(before[:, 0] - before[:, 1], axis=1)
        consistency = np.linalg.norm(vals[:, 3] - vals[:, 5], axis=2).mean(1)
        feats.append(np.column_stack([jump.max(1), jump.min(1), in_diff, out_diff, consistency]))
    f = np.mean(feats, 0)
    boundary = distance(shape.boundary, points(q))
    valid = covers(shape.buffer(0.035), points(q)) & (t < 0.39 * length)
    if not valid.any():
        return []
    edge = np.exp(-0.5 * (boundary / 0.16) ** 2)
    v = (
        0.39 * np.minimum(f[:, 0], 80)
        + 0.22 * np.minimum(f[:, 1], 50)
        + 0.18 * np.minimum(f[:, 2] - f[:, 3], 50)
        - 0.15 * np.minimum(f[:, 4], 65)
        + 11 * edge
        - 2.8 * abs(t)
    )
    opts = []
    choices = [np.argmin(abs(t)), *np.argsort(-np.where(valid, v, -1e6), kind="stable")]
    for i in choices:
        if not valid[i] or any(abs(t[i] - o[0]) < 0.29 for o in opts):
            continue
        xy = q[i]
        if boundary[i] < 0.095:
            xy = np.asarray(nearest_points(shape.boundary, Point(xy))[0].coords[0])
        opts.append((t[i], xy, np.r_[f[i], edge[i], abs(t[i]), v[i]]))
        if len(opts) >= 3:
            break
    return opts


def alternatives(seed, readers, shape):
    if len(seed) != 2 or not 1.1 < np.linalg.norm(seed[1] - seed[0]) < 22:
        return EMPTY, np.empty((0, 0))
    candidates = []
    evidence = []
    for i, p in enumerate(axis_candidates(seed, readers)):
        a = stop_choices(*p, readers, shape)
        b = stop_choices(*p[::-1], readers, shape)
        for _, first, fa in a:
            for _, last, fb in b:
                candidates.append(np.stack([first, last]))
                evidence.append(np.r_[np.minimum(fa, fb), np.maximum(fa, fb), i == 0])
    if not candidates:
        return EMPTY, np.empty((0, 0))
    paths = np.asarray(candidates)
    # Always keep the submitted span as a true fallback to compare against the optical fit.
    edges = np.asarray(evidence)
    paths = np.concatenate([[seed], paths])
    edges = np.vstack([edges[0], edges])
    keep = wings.unique(paths, 0.07)
    keep = keep[covers(shape.buffer(0.002), linestrings(paths[keep]))]
    if not len(keep):
        return EMPTY, np.empty((0, 0))
    paths = paths[keep]
    edges = edges[keep]
    feat = contrasts(readers, paths)
    angle = abs(units(paths[:, 1] - paths[:, 0]) @ units(seed[1] - seed[0]))
    moves = np.linalg.norm(paths - seed, axis=2)
    x = np.column_stack(
        [
            feat,
            edges,
            angle,
            moves.min(1),
            moves.max(1),
            np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1),
        ]
    )
    # Compare each fitted colour break and its two ends directly to the original stroke.
    return paths, np.column_stack(
        [x, np.broadcast_to(x[0, :30], (len(x), 30)), x[:, :30] - x[0, :30]]
    ).astype("f4")


@cache
def registered():
    card = json.loads(STEM.with_suffix(".json").read_bytes())
    path = STEM.with_suffix(".npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != card["weights"]:
        raise ValueError("Unregistered crease fit")
    with np.load(path, allow_pickle=False) as f:
        return card, dict(f)


def choose(paths, x, head):
    bearing, end, overlap = wings.estimates(x, head).T
    s = 0.50 * bearing + 0.32 * end + 0.18 * overlap
    s[0] = 0.0
    return int(np.argmax(s)), s


def apply(graph, roof, g, views):
    """Only a free aerial branch may move. Shared nodes and closed faces keep their topology."""
    eligible = [
        q
        for q in graph["lines"]
        if q.get("source") == "aerial wing valley"
        and q["kind"] == "valley"
        and len(q["points"]) == 2
        and not wings.protected(q)
        and not q.get("faces")
        and not q.get("faceSpans")
    ]
    if not eligible:
        return graph
    card, head = registered()
    readers = [frame(v) for v in views]
    shape = scale(roof, xfact=g, yfact=g, origin=(0, 0))
    lines = list(graph["lines"])
    changes = []
    for q in eligible:
        seed = np.asarray(q["points"]) * g
        paths, x = alternatives(seed, readers, shape)
        if not len(paths) or not np.allclose(paths[0], seed):
            continue
        from . import wing_crease_agreement as agreement

        _, s = choose(paths, x, head)
        votes = agreement.evidence(paths, x, s)
        j = agreement.decide(votes, s, card["improvement"], card.get("agreement"))
        if not j:
            continue
        new = paths[j] / g
        others = [p for p in lines if p["id"] != q["id"]]
        if (
            wings.pitches.conflicts(new, others, g)
            or wings.pitches.same_branch(
                paths[j], [np.asarray(p["points"])[[0, -1]] * g for p in others]
            ).any()
        ):
            continue
        # Preserve explicit contacts at junctions. Both ends may move along an eave.
        nodes = (
            np.array(
                [pt for line in others for pt in [line["points"][0], line["points"][-1]]]
            ).reshape(-1, 2)
            * g
        )
        if len(nodes):
            connect = np.linalg.norm(seed[:, None] - nodes, axis=2) < 0.18
            if (connect & (np.linalg.norm(paths[j, :, None] - nodes, axis=2) > 0.25)).any():
                continue
        attached = next(
            (c for c in graph.get("roofFaces", []) if c["id"] == q.get("openInFace")), None
        )
        if attached and not Polygon(attached["ring"], attached.get("holes", [])).buffer(
            0.05 / g
        ).covers(LineString(new)):
            continue
        edge = LineString(new)
        forbidden = [
            a for a in graph.get("roofAttachments", []) if edge.intersects(Polygon(a["ring"]))
        ]
        if forbidden or wings.pitches.conflicts(new, graph.get("terraceSteps", []), g):
            continue
        revised = {**q, "points": new.round(6).tolist(), "opticalJunctionFit": True}
        lines[lines.index(q)] = revised
        changes.append(dict(line=q["id"], before=q["points"], after=revised["points"]))
    if not changes:
        return graph
    result = {
        **graph,
        "lines": lines,
        "wingCreaseFit": dict(changes=changes, weights=card["weights"]),
    }
    from .roof_form_router import envelope_ok

    return result if envelope_ok(result, roof, g) else graph
