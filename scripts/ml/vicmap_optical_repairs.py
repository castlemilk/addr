"""Long-range line evidence and bounded replacement of conflicting inherited roof creases."""

import cv2
import numpy as np
from shapely import covers, linestrings
from shapely.geometry import Polygon

from . import vicmap_junction_folds as previous
from . import vicmap_long_folds as native


def strip_candidates(photo, roof, g, attachments):
    """Integrate signed cross-roof changes along straight strips, including faint broken seams."""
    origin = np.maximum(np.floor(roof.bounds[:2]).astype(int) - 4, 0)
    top = np.minimum(np.ceil(roof.bounds[2:]).astype(int) + 5, photo.size)
    gray = np.asarray(photo.crop((*origin, *top)).convert("L"), dtype=np.float32) / 255
    h, w = gray.shape
    side = int(np.ceil(np.hypot(h, w))) + 4
    mask = np.zeros_like(gray, np.uint8)
    for ring, value in [(roof.exterior, 1), *((r, 0) for r in roof.interiors)]:
        cv2.fillPoly(mask, [np.rint(np.asarray(ring.coords) - origin).astype("int32")], value)
    allowed = roof.buffer(0.025 / g)
    for a in attachments:
        if a.get("ring"):
            part = Polygon(a["ring"], a.get("holes", []))
            if part.is_valid:
                allowed = allowed.difference(part.buffer(-0.06 / g))
    raw = cv2.GaussianBlur(gray, (0, 0), max(0.60, 0.16 / g))
    marg = cv2.distanceTransform(mask, cv2.DIST_L2, 5) * g
    edge = np.asarray(roof.simplify(0.35 / g).exterior.coords)
    v = np.diff(edge, axis=0)
    aspects = np.degrees(np.arctan2(v[:, 1], v[:, 0]))[np.argsort(-np.linalg.norm(v, axis=1))[:3]]
    angles = np.unique(
        np.round(np.r_[np.arange(0, 180, 6), *((aspects + a) % 180 for a in (0, 45, 90, 135))], 1)
    )
    all_runs = []
    all_scores = []
    gap = max(3, int(round(1.30 / g)))
    span = max(5, int(round(2.0 / g)))
    n = max(2, int(round(0.44 / g)))
    kernel = np.ones((1, gap), np.uint8)
    for ang in angles:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), float(ang), 1.0)
        M[:, 2] += np.array([(side - w) / 2, (side - h) / 2])
        L = cv2.warpAffine(raw, M, (side, side))
        D = cv2.warpAffine(marg, M, (side, side))
        paired = (D > 0.24) & (np.roll(D, n, 0) > 0.11) & (np.roll(D, -n, 0) > 0.11)
        if paired.sum() < 18:
            continue
        a, b = np.roll(L, n, 0), np.roll(L, -n, 0)
        jump = cv2.blur((a - b) * paired, (span, 1))
        cap = cv2.blur((L - 0.5 * (a + b)) * paired, (span, 1))
        response = (abs(jump) + 1.35 * abs(cap)) * paired
        high = max(0.022, float(np.quantile(response[paired], 0.81)))
        smooth = cv2.blur(response, (max(3, span // 2), 1))
        peak = cv2.dilate(smooth, np.ones((max(3, n), 1), np.uint8))
        hit = (smooth >= 0.87 * peak) & (smooth >= high * 0.82) & paired
        linked = (
            cv2.morphologyEx(hit.astype("uint8"), cv2.MORPH_CLOSE, kernel).astype(bool) & paired
        )
        row, x0 = np.where(linked & ~np.pad(linked[:, :-1], ((0, 0), (1, 0))))
        ry, x1 = np.where(linked & ~np.pad(linked[:, 1:], ((0, 0), (0, 1))))
        if not np.array_equal(row, ry):
            raise ValueError("Unpaired evidence run")
        valid = (x1 - x0) * g >= 1.45
        row, x0, x1 = row[valid], x0[valid], x1[valid]
        if not len(row):
            continue
        cs = np.pad(np.cumsum(response, 1), ((0, 0), (1, 0)))
        direct = (cs[row, x1 + 1] - cs[row, x0]) / (x1 - x0 + 1)
        score = direct * np.sqrt(np.minimum(12, (x1 - x0) * g))
        inv = cv2.invertAffineTransform(M)
        kept = []
        for i in np.argsort(-score, kind="stable"):
            if any(
                abs(row[i] - row[j]) * g < 0.39
                and min(x1[i], x1[j]) - max(x0[i], x0[j]) > 0.57 * min(x1[i] - x0[i], x1[j] - x0[j])
                for j in kept
            ):
                continue
            kept.append(i)
            ends = np.array([[x0[i], row[i]], [x1[i], row[i]]])
            all_runs.append(ends @ inv[:, :2].T + inv[:, 2] + origin)
            all_scores.append(score[i])
            if len(kept) == 7:
                break
    if not all_runs:
        return native.EMPTY
    order = np.argsort(-np.asarray(all_scores), kind="stable")
    ps = native.pack_paths(np.asarray(all_runs)[order], g)
    return ps[covers(allowed, linestrings(ps))]


def repair(prior, paths, prob, quality, g, policy, route):
    """A conflicting claim must beat its strongest incumbent. Undisputed lines keep their type."""
    if not prior or not len(paths):
        return prior
    n = len(prior)
    typ = prob[:, 1:]
    choice = typ.argmax(1)
    quality = 0.52 + 0.48 * np.clip(quality, 0, 1)
    merit = typ[np.arange(len(paths)), choice] * quality
    kept = []
    out = {}
    strength = {}
    length = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1) * g
    for i, line in enumerate(prior):
        k = native.KINDS.index(line["kind"])
        strength[i] = typ[i, k] * quality[i]
        out[i] = line
    # Collapse near-identical spans first. Mere crossings between inherited lines do not
    # disqualify a real crest. The normal comparison below resolves new contradictory evidence.
    for i in sorted(out, key=lambda i: -(strength[i] + 0.018 * min(12, length[i]))):
        if any(
            min(length[i], length[j]) > 0.72 * max(length[i], length[j])
            and native.junctions.support.overlaps(paths[i], paths[j], 0.35 / g)
            for j in kept
        ):
            continue
        kept.append(i)
    added = 0
    challengers = np.arange(n, len(paths))
    challengers = challengers[np.argsort(-merit[n:], kind="stable")]
    for i in challengers:
        if merit[i] < policy["admit"]:
            break
        if length[i] < 1.35:
            continue
        conflicts = [j for j in kept if previous.conflicts(paths[i], paths[j], g)]
        if any(j >= n for j in conflicts):
            continue
        if conflicts:
            if merit[i] < max(strength[j] for j in conflicts) + policy["margin"]:
                continue
            # Prefer a complete inherited span if a proposed collinear fragment would clip it.
            if any(
                length[i] < 0.79 * length[j]
                and previous.support.overlaps(paths[i], paths[j], 0.50 / g)
                for j in conflicts
            ):
                continue
            kept = [j for j in kept if j not in conflicts]
        elif merit[i] < policy["free"]:
            continue
        out[i] = dict(
            kind=native.KINDS[choice[i]],
            points=paths[i].round(5).tolist(),
            source="native optical repair",
            score=round(float(merit[i]), 5),
        )
        kept.append(i)
        added += 1
        if added >= policy["limit"]:
            break
    return [out[j] for j in kept]
