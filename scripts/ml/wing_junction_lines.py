"""Fit the branches of an intersecting roof to one shared optical junction."""

import hashlib
import json
from collections import defaultdict
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import LineString, Point

from .aerial_valley_geometry import skeleton_paths
from .experiments.roof_benchmark import roof_network_fit as optical
from .intersecting_pitch_evidence import cross, units
from .roof_shape_model import estimates

MODEL = Path(__file__).parent / "data/fold-model/wing-junction-lines-v1"


def features(view, paths):
    p = (paths - view.origin) * view.scale
    # Reject isolated texture by measuring the optical signal over the first,
    # middle and last thirds of each path, at two widths of the meeting planes.
    z = view.sample(view.gray, p, [-0.80, -0.42, -0.24, -0.11, 0, 0.11, 0.24, 0.42, 0.80], 21)
    narrow = z[:, :, 4] - (z[:, :, 2] + z[:, :, 6]) / 2
    broad = z[:, :, 1:3].mean(2) - z[:, :, 6:8].mean(2)
    wide = z[:, :, 0] - z[:, :, -1]
    cols = []
    for arr in (narrow, broad, wide):
        median = np.median(arr, axis=1)
        sign = np.where(median >= 0, 1, -1)
        thirds = np.stack([np.median(s, axis=1) for s in np.split(arr, 3, axis=1)], axis=1)
        cols.extend(
            [
                abs(median),
                np.min(thirds * sign[:, None], axis=1),
                np.mean(abs(arr), axis=1),
                np.quantile(arr * sign[:, None], 0.20, axis=1),
            ]
        )
    cols.extend([np.median(narrow, axis=1), np.median(np.ptp(z, axis=2), axis=1)])
    delta = p[:, 1] - p[:, 0]
    length = np.linalg.norm(delta, axis=1)
    if len(view.segments):
        seg = view.segments
        u = units(delta)
        su = units(seg[:, 1] - seg[:, 0])
        offset = seg[None] - p[:, None, :1]
        along = np.einsum("nkpi,ni->nkp", offset, u)
        overlap = (np.minimum(along.max(2), length[:, None]) - np.maximum(along.min(2), 0)).clip(0)
        dist = abs(cross(offset, u[:, None, None])).mean(2) * view.g
        accept = (abs(u @ su.T) > 0.98) & (dist < 0.35)
        share = overlap / length[:, None].clip(1e-6)
        cols.extend([(share * accept).max(1), (share * accept * np.exp(-dist / 0.18)).max(1)])
    else:
        cols.extend([np.zeros(len(p))] * 2)
    return np.column_stack(cols)


@cache
def weights():
    path = MODEL.with_suffix(".npz")
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    if hashlib.sha256(path.read_bytes()).hexdigest() != card["sha256"]:
        raise ValueError("Unexpected junction line weights")
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def refine(photo, roof, g, views, lines, strong):
    """Use the same junction for each incident line; a visible crease can adjust its bearing."""
    by_node = defaultdict(list)
    for i, line in enumerate(lines):
        if line["kind"] not in ("ridge", "valley") or len(line["points"]) != 2:
            continue
        for p in line["points"]:
            by_node[tuple(np.round(p, 5))].append(i)
    hubs = {
        k: ix
        for k, ix in by_node.items()
        if sum(lines[i]["kind"] == "valley" for i in ix) >= 1
        and sum(lines[i]["kind"] == "ridge" for i in ix) >= 2
        and len(ix) >= 3
    }
    if not hubs:
        return None
    # Equal-pitch bisectors give an independent junction estimate. Use them only
    # when they begin at the same inward eave and the photographic fit is nearby.
    branches = list(skeleton_paths(roof, g))
    light = optical.lab_lightness(photo)
    mask = np.zeros(light.shape, np.uint8)
    for ring, fill in [(roof.exterior, 1), *((h, 0) for h in roof.interiors)]:
        cv2.fillPoly(mask, [np.rint(ring.coords).astype(np.int32)], fill)
    adjusted = {}
    agreed = set()
    for k, ix in hubs.items():
        signals = []
        for i in ix:
            a, b = np.array(lines[i]["points"])
            signal = optical._shift(light, mask, a, b, g)
            if signal is not None:
                signals.append(signal)
        if len(signals) < 2 or not any(
            abs(a[0] @ b[0]) < 0.9 for i, a in enumerate(signals) for b in signals[:i]
        ):
            continue
        norms, dist, weight = zip(*signals, strict=True)
        w = np.sqrt(weight)
        A = np.vstack((np.eye(2) * 0.42, np.array(norms) * w[:, None]))
        shift = np.linalg.lstsq(A, np.r_[0, 0, np.array(dist) * w], rcond=None)[0]
        pt = np.asarray(k) + shift / g
        witnesses = []
        for i in ix:
            if lines[i]["kind"] != "valley":
                continue
            ray = np.asarray(lines[i]["points"])
            other = max(ray, key=lambda p: np.linalg.norm(p - k))
            for outlet, tip, _ in branches:
                if (
                    np.linalg.norm(other - outlet) * g < 0.75
                    and np.linalg.norm(pt - tip) * g < 0.80
                    and np.linalg.norm(np.asarray(k) - tip) * g < 0.9
                ):
                    witnesses.append(tip)
        if witnesses:
            # One vote per independent geometry, even if two arms reach it.
            tip = min(witnesses, key=lambda p: np.linalg.norm(p - pt))
            delta = (tip - np.array(k)) * g
            if np.linalg.norm(tip - pt) * g < 0.23 or delta @ shift > 0:
                pt = (pt + 2 * tip) / 3
                agreed.add(k)
        if np.linalg.norm(shift) <= 1.15 and roof.contains(Point(pt)):
            adjusted[k] = pt
    if len(adjusted) < (1 if strong else 2):
        return None
    kept = []
    for line in lines:
        p = np.array(line["points"])
        keys = [tuple(np.round(v, 5)) for v in p]
        if not any(k in adjusted for k in keys):
            continue
        path = np.array([adjusted.get(k, q) for k, q in zip(keys, p, strict=True)])
        if line["kind"] == "valley" and sum(k in adjusted for k in keys) == 1:
            j = 0 if keys[0] in adjusted else 1
            hub, end = path[j], path[1 - j]
            confirmed = [
                outlet
                for outlet, tip, _ in branches
                if np.linalg.norm(outlet - end) * g < 0.48 and np.linalg.norm(tip - hub) * g < 0.75
            ]
            path = (
                np.stack((hub, confirmed[0]))
                if confirmed and keys[j] in agreed
                else fit_outlet(hub, end, roof, g, views)
            )
        if (
            roof.buffer(0.002 / g).covers(LineString(path))
            and np.linalg.norm(np.diff(path, axis=0)) * g > 0.60
        ):
            kept.append(
                {**line, "points": path.round(6).tolist(), "source": "photographed pitch junction"}
            )
    parallel_returns(kept, lines, roof, g, views)
    valleys = [q for q in kept if q["kind"] == "valley"]
    if not valleys:
        return None
    # Unsupported exterior pieces never veto the shared junction. Crossings
    # between the retained rays must still resolve to a single node.
    edges = [LineString(q["points"]) for q in kept]
    if any(a.crosses(b) for i, a in enumerate(edges) for b in edges[:i]):
        return None
    return kept, [
        dict(point=pt.round(6).tolist(), id=f"wing-junction-{i}")
        for i, pt in enumerate(adjusted.values())
    ]


def parallel_returns(kept, prior, roof, g, views):
    """Repeated returns draining the same side of a straight crest share a plane direction."""
    seed = {q["id"]: np.asarray(q["points"]) for q in prior}
    crests = [np.asarray(q["points"]) for q in prior if q["kind"] == "ridge"]
    outer = np.asarray(roof.exterior.coords[:-1])
    sides = units(np.roll(outer, -1, axis=0) - outer)
    inward = cross(np.roll(sides, 1, axis=0), sides) * (1 if roof.exterior.is_ccw else -1) < -0.55
    if not inward.any():
        return
    inside_corners = outer[inward]

    def near_corner(point):
        return np.linalg.norm(inside_corners - point, axis=1).min() * g < 0.65

    def shares_crest(node, axis):
        return any(
            np.linalg.norm(r - node, axis=1).min() * g < 0.12
            and abs(units(r[1] - r[0]) @ axis) > 0.975
            for r in crests
        )

    eligible = []
    for q in kept:
        if q["kind"] != "valley":
            continue
        h, e = np.asarray(q["points"])
        s = seed[q["id"]]
        if np.linalg.norm(h - s[1]) < np.linalg.norm(h - s[0]):
            s = s[::-1]
        eligible.append((q, h, e, s))
    for i, (first, h, e, s) in enumerate(eligible):
        for second, k, f, t in eligible[:i]:
            span = np.linalg.norm(k - h) * g
            u, v = units(s[1] - s[0]), units(t[1] - t[0])
            if not 2.5 < span < 20 or u @ v < 0.965:
                continue
            crest_axis = units(t[0] - s[0])

            if not shares_crest(s[0], crest_axis) or not shares_crest(t[0], crest_axis):
                continue
            # The better-located side has a real re-entrant eave near its outlet.
            # Transfer its bearing to the other wing only. Neither valley is
            # generated by symmetry, and both still need a photographed junction.
            if near_corner(s[1]) == near_corner(t[1]):
                continue
            if near_corner(s[1]):
                anchor, shoulder, target, target_tip, target_end = h, e, second, k, f
            else:
                anchor, shoulder, target, target_tip, target_end = k, f, first, h, e
            axis = units(shoulder - anchor)
            # A local line detector supplies a separate observation of the
            # bearing on the better-supported wing. Pool its finite runs.
            seen = []
            for view in views:
                seg = view.segments / view.scale + view.origin
                delta = seg - anchor
                size = np.linalg.norm(np.diff(seg, axis=1)[:, 0], axis=1)
                su = units(seg[:, 1] - seg[:, 0])
                reach = np.linalg.norm(shoulder - anchor)
                pos = delta @ axis
                overlap = (np.minimum(pos.max(1), reach) - np.maximum(pos.min(1), 0)).clip(0)
                ok = (
                    (abs(su @ axis) > 0.96)
                    & (overlap > 0.38 * reach)
                    & (abs(cross(delta, axis)).mean(1) * g < 0.45)
                )
                for j in np.flatnonzero(ok):
                    seen.append((size[j] * g, su[j] * np.sign(su[j] @ axis)))
            if not seen:
                continue
            direction = units(sum(size * u for size, u in seen) + axis)
            length = np.dot(target_end - target_tip, direction)
            if length * g < 0.8:
                continue
            end = target_tip + length * direction
            path = LineString([target_tip, end])
            if not roof.covers(path):
                cut = path.intersection(roof)
                if cut.geom_type != "LineString" or cut.is_empty:
                    continue
                end = np.asarray(cut.coords[-1])
            if np.linalg.norm(end - target_end) * g > 1.4:
                continue
            target["points"] = np.stack((target_tip, end)).round(6).tolist()


def fit_outlet(hub, end, roof, g, views):
    axis = units(end - hub)
    distance = np.linalg.norm(end - hub) * g
    normal = axis[::-1] * [-1, 1]
    ring = min((roof.exterior, *roof.interiors), key=Point(end).distance)
    near = ring.distance(Point(end)) * g
    alternatives = [end]
    if near < 0.50:
        station = ring.project(Point(end))
        for along in np.arange(-1.28, 1.29, 0.16):
            alternatives.append(
                np.array(ring.interpolate((station + along / g) % ring.length).coords[0])
            )
    else:
        for across in np.arange(-0.64, 0.65, 0.16):
            alternatives.append(end + normal * across / g)
    # A short valley may terminate against a raised eave, or at another seam
    # just inside the outline. Only use shorter rays where the pixels support it.
    ends = np.asarray(alternatives)
    reaches = units(ends - hub)
    paths = np.stack([np.broadcast_to(hub, ends.shape), ends], axis=1)
    paths = np.concatenate(
        [
            paths,
            *[
                np.stack((paths[:, 0], ends - reaches * d / g), axis=1)
                for d in (0.40, 0.80, 1.20)
                if d < 0.3 * distance
            ],
        ]
    )
    scores = np.mean([estimates(features(v, paths), weights()).ravel() for v in views], axis=0)
    movement = np.linalg.norm(paths[:, 1] - end, axis=1) * g
    score = scores - 0.040 * movement
    order = np.argsort(-score, kind="stable")
    for i in order:
        if roof.buffer(0.002 / g).covers(LineString(paths[i])):
            return paths[i]
    return paths[0]
