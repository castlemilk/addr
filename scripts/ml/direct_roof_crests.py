"""Independent ridge, hip and apex predictions in the native roof frame; v8 valley weights are retained."""

import hashlib
import json
from functools import lru_cache

import cv2
import numpy as np
from shapely.geometry import Point
from shapely.ops import nearest_points

from . import direct_valley_inference as valley
from .direct_valleys import REGISTRATION as PARENT
from .direct_valleys import inputs, roof_chip

REGISTRATION = PARENT.with_name("direct-roof-crests-v9.json")
KINDS = ("ridge", "hip")


def aligned_fields(chip, engine):
    variants = []
    for trans, fy, fx in valley.VIEWS:
        view = chip.swapaxes(0, 1) if trans else chip
        variants.append(view[:: -1 if fy else 1, :: -1 if fx else 1])
    v8, crests = engine.run(["valleys", "crests"], {"roof": inputs(variants)})

    def restore(data, groups, point=False):
        for k, (trans, fy, fx) in enumerate(valley.VIEWS):
            a = data[k, :, :: -1 if fy else 1, :: -1 if fx else 1].copy()
            for start in groups:
                if fx:
                    a[start + 4] *= -1
                    a[start + 6] *= -1
                if fy:
                    a[start + 4] *= -1
                    a[start + 7] *= -1
            if point:
                if fx:
                    a[17] *= -1
                if fy:
                    a[18] *= -1
            if trans:
                a = a.swapaxes(1, 2)
                for start in groups:
                    a[start + 3] *= -1
                    a[[start + 6, start + 7]] = a[[start + 7, start + 6]]
                if point:
                    a[[17, 18]] = a[[18, 17]]
            data[k] = a
        out = data.mean(axis=0)
        for start in groups:
            out[start : start + 3] = 1 / (1 + np.exp(-np.clip(out[start : start + 3], -20, 20)))
        if point:
            out[16] = 1 / (1 + np.exp(-np.clip(out[16], -20, 20)))
        return out

    return restore(v8, (0,)), restore(crests, (0, 8), True)


def peaks(heat, mask, limit, floor=0.20):
    maxima = (heat == cv2.dilate(heat, np.ones((5, 5), np.uint8))) & mask & (heat >= floor)
    y, x = np.nonzero(maxima)
    order = np.argsort(-heat[y, x], kind="stable")[:limit]
    return [(int(x[j]), int(y[j])) for j in order]


def apex_points(fields, chip, origin, step, roof, g):
    heat = fields[16]
    mask = cv2.dilate(chip[1::2, 1::2, 3], np.ones((3, 3), np.uint8)) > 0
    result = []
    for x, y in peaks(heat, mask, 18):
        at = np.s_[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2]
        yy, xx = np.mgrid[at]
        weights = np.maximum(heat[at] - 0.16, 0) ** 3
        weights /= weights.sum()
        xy = np.array(
            [((xx + fields[17][at]) * weights).sum(), ((yy + fields[18][at]) * weights).sum()]
        )
        p = (2 * xy + 0.5) * step + origin
        pt = Point(p)
        if not roof.covers(pt):
            if pt.distance(roof) * g > 0.42:
                continue
            p = np.asarray(nearest_points(pt, roof)[1].coords[0])
        if any(np.linalg.norm(p - other["point"]) * g < 0.65 for other in result):
            continue
        result.append(
            dict(
                id=f"crest-apex-{len(result) + 1}",
                point=p.round(4).tolist(),
                score=round(float(heat[y, x]), 6),
            )
        )
    return result


def anchored(points, summits, g, kind):
    p = points.copy()
    d = p[1] - p[0]
    length = np.linalg.norm(d)
    if length < 1e-6:
        return p
    normal = np.array([-d[1], d[0]]) / length
    pairs = []
    for apex in summits:
        if apex["score"] < 0.52:
            continue
        tip = np.array(apex["point"])
        for i in (0, 1):
            offset = tip - p[i]
            distance = np.linalg.norm(offset)
            if (
                distance * g <= 1.20
                and distance < 0.28 * length
                and abs(offset @ normal) * g <= 0.55
            ):
                pairs.append((distance * g, i, tip))
    used = set()
    for _, idx, tip in sorted(pairs, key=lambda v: v[0]):
        if idx not in used:
            p[idx] = tip
            used.add(idx)
            if kind == "hip":
                break
    return p


def ridge_connections(m, summits, origin, step, g):
    # Two detected summit points can bound a ridge where its learned centre and shaft agree.
    candidates = []
    strong = [r for r in summits if r["score"] >= 0.50][:10]
    for i, a in enumerate(strong):
        for b in strong[i + 1 :]:
            native = np.asarray([a["point"], b["point"]])
            if np.linalg.norm(native[1] - native[0]) * g < 1.7:
                continue
            line = ((native - origin) / step - 0.5) / 2
            vec = line[1] - line[0]
            ux, uy = vec / np.linalg.norm(vec)
            axis = np.array([ux * ux - uy * uy, 2 * ux * uy])
            pts = line[0] + np.linspace(0.14, 0.86, 13)[:, None] * vec
            shaft = valley.sample(m[1], pts)
            rotation = np.stack([valley.sample(m[3], pts), valley.sample(m[4], pts)], axis=1) @ axis
            middle = valley.sample(m[0], pts[4:9]).max()
            if (
                shaft.mean() < 0.49
                or np.quantile(shaft, 0.2) < 0.31
                or rotation.mean() < 0.35
                or middle < 0.38
            ):
                continue
            score = (
                0.36 * shaft.mean()
                + 0.29 * middle
                + 0.23 * min(a["score"], b["score"])
                + 0.12 * np.clip(rotation.mean(), 0, 1)
            )
            candidates.append((float(score), native))
    return candidates


def line_candidates(m, kind, chip, origin, step, roof, g, summits):
    lines = []
    for x, y in peaks(m[0], chip[1::2, 1::2, 3] > 0, 26):
        fit = valley.fit_peak(m, x, y)
        if fit:
            pts, score = fit
            lines.append((score, anchored(pts * step + origin, summits, g, kind)))
    if kind == "ridge":
        lines.extend(ridge_connections(m, summits, origin, step, g))
    result = []
    seen = []
    for score, raw in sorted(lines, key=lambda item: -item[0]):
        line = valley.bound_line(raw, roof, g)
        if line is None or any(valley.duplicate(line, b, g) for b in seen):
            continue
        seen.append(line)
        result.append(
            dict(
                id=f"crest-{kind}-{len(result) + 1}",
                kind=kind,
                source="directRoofCrests",
                points=line.round(4).tolist(),
                score=round(score, 6),
            )
        )
    return result


def candidates(photo, roof, g, engine):
    if not roof.is_valid:
        # Preserve the parent's handling of raw registered rings for the valley comparison.
        valid = roof.buffer(0)
    else:
        valid = roof
    chip, origin, step = roof_chip(photo, roof, g)
    old, m = aligned_fields(chip, engine)
    points = apex_points(m, chip, origin, step, valid, g)
    result = {
        k: line_candidates(m[i * 8 : i * 8 + 8], k, chip, origin, step, valid, g, points)
        for i, k in enumerate(KINDS)
    }
    return {**result, "apex": points, "valley": valley.decode(old, chip, origin, step, roof, g)}


def select(candidates, thresholds, g):
    lines = [r for r in candidates["valley"] if r["score"] >= thresholds["valley"]]
    occupied = [np.asarray(r["points"]) for r in lines]
    proposals = sorted(
        (r for k in KINDS for r in candidates[k] if r["score"] >= thresholds[k]),
        key=lambda r: -(r["score"] - thresholds[r["kind"]]),
    )
    for r in proposals:
        p = np.asarray(r["points"])
        if not any(valley.duplicate(p, b, g) for b in occupied):
            lines.append(r)
            occupied.append(p)
    return lines, [p for p in candidates["apex"] if p["score"] >= thresholds["apex"]]


@lru_cache(maxsize=2)
def registered(raw):
    card = json.loads(raw)
    path = REGISTRATION.with_name(card["onnxFile"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != card["checkpointSha256"]:
        raise ValueError("Registered roof weights do not match the file")
    return valley.session(path), card


def predict(photo, roof, g):
    engine, card = registered(REGISTRATION.read_bytes())
    lines, points = select(candidates(photo, roof, g, engine), card["thresholds"], g)
    return dict(
        version="direct-roof-crests-v9",
        checkpointSha256=card["checkpointSha256"],
        status="predicted" if lines or points else "no_supported_lines",
        lines=lines,
        apexes=points,
        visibleSeams=[],
    )
