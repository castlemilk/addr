"""Select complete straight eaves relative to the other supported lines of a single roof."""

import cv2
import numpy as np
from shapely import Polygon
from shapely.geometry.polygon import orient

from . import roof_corner_anchors as anchors
from .roof_straight_runs import count, regular


def support(scores, n, span):
    """An outlier gets one vote even if it is the longest line in the crop."""
    shifts = np.mgrid[-18:19, -18:19].reshape(2, -1).T * 0.1
    ix = np.round((n @ shifts.T - anchors.DELTA[0]) / 0.1).astype(int)
    blurred = cv2.GaussianBlur(scores.astype("f"), (11, 1), 1.7)
    weights = np.clip(span / 3.0, 0.28, 1.0)
    values = np.take_along_axis(blurred, ix, axis=1)
    votes = np.minimum(1.0, values / 0.66) * weights[:, None]
    dist = np.linalg.norm(shifts, axis=1)
    total = votes.sum(0)
    results = []
    for i in range(len(n)):
        leave = total - votes[i]
        cost = leave / (weights.sum() - weights[i]) - 0.05 * dist
        j = cost.argmax()
        agreeing = (values[:, j] > 0.39) & (span > 0.8)
        agreeing[i] = False
        independent = (np.abs(n[agreeing] @ n[agreeing].T) < 0.45).any()
        close = dist < 0.2
        if cost[close].max() > cost[j] - 0.042:
            j = np.argmax(np.where(close, cost, -10))
        results.append((shifts[j], float(cost[j]), independent and agreeing.sum() >= 3))
    return results


def moves(p, g, score):
    if (
        len(p.interiors) > 0
        or anchors.spans(p)[3].min() * g < 0.24
        or regular(p) < 0.976
        or count(p) < 6
    ):
        return []
    a, t, n, span = anchors.spans(p)
    if (abs(np.sum(n * np.roll(t, 1, 0), axis=1)) < 0.93).any():
        return []
    primary = support(score, n, span * g)
    results = []
    for i, (offset, consensus, ok) in enumerate(primary):
        if not ok or span[i] * g < 1.45 or consensus < 0.48:
            continue
        centre = n[i] @ offset
        delta = anchors.DELTA - centre
        s = score[i]
        initial = float(s[abs(delta) <= 0.26].max())
        peak = np.argmax(
            np.where((abs(delta) > 0.30) & (abs(delta) <= 1.84), s - 0.05 * abs(delta), -10)
        )
        neighborhood = abs(delta - delta[peak]) < 0.24
        true = float(np.average(delta[neighborhood], weights=s[neighborhood] ** 2 + 1.0e-6))
        if abs(true) < 0.32 or initial >= s[peak]:
            continue
        # A bounded move leaves a tenth of a metre at an uncertain edge.
        amount = true - np.sign(true) * 0.105
        q = anchors.adjust(a, i, amount, n, t, g)
        if q is None or (q ^ p).area / p.area > 0.115:
            continue
        adjacent = []
        for k in (i - 1, (i + 1) % len(a)):
            adjacent.append(float(score[k, abs(anchors.DELTA - offset @ n[k]) <= 0.36].max()))
        base = s[peak] - initial - 0.04 * abs(true)
        value = base * (0.60 + 0.40 * min(adjacent)) * min(1.0, 0.35 + 0.8 * consensus)
        if value <= 0:
            continue
        results.append(
            (
                float(value),
                q,
                dict(
                    index=i,
                    move=amount,
                    old=initial,
                    new=float(s[peak]),
                    offset=offset.tolist(),
                    supports=adjacent,
                    consensus=consensus,
                ),
            )
        )
    return sorted(results, key=lambda v: -v[0])


def lock(p, draft, g, scores):
    """Keep previously observed projecting tips and shoulders without flexing the intervening eave."""
    if p.interiors or draft.interiors or count(draft) < 6 or regular(draft) < 0.9995:
        return draft, []
    old = np.asarray(orient(p, 1).exterior.coords)[:-1]
    a, t, n, span = anchors.spans(draft)
    events = []
    moved = a.copy()
    for i, start in enumerate(a):
        # The old ring may have been split into many short fragments under a tree.
        j = (i + 1) % len(a)
        convex = [np.dot(t[i - 1], n[i]) > 0.93, np.dot(t[j], n[i]) < -0.93]
        if not any(convex) or span[i] * g < 1.1:
            continue
        projection = (old - start) @ t[i] / span[i]
        outside = (old - start) @ n[i] * g
        # Do not transfer an adjacent wing across a recess. Ignore endpoints belonging to a different side.
        candidates = (
            (projection >= -0.025) & (projection <= 1.025) & (outside > 0.24) & (outside < 1.36)
        )
        if not all(convex):
            candidates &= projection > 0.22 if not convex[0] else projection < 0.78
        if not candidates.any():
            continue
        dx = projection[candidates]
        if np.ptp(dx) * span[i] * g < 0.36 and np.max(outside[candidates]) < 0.55:
            continue
        distance = float(np.max(outside[candidates]))
        extend = distance
        s = scores[i]
        allowed = (anchors.DELTA >= distance - 0.13) & (anchors.DELTA <= distance + 0.20)
        peak = np.argmax(np.where(allowed, s, -1))
        if s[peak] > 0.52:
            extend = float(anchors.DELTA[peak])
        # Pin paired ends of a short projecting cap. At a shoulder protect the old return too.
        if not all(convex):
            step = span[i - 1 if not convex[0] else j] * g
            extend = min(extend, step - 0.32)
        if extend < 0.22:
            continue
        top = moved.copy()
        top[[i, j]] += n[i] * extend / g
        q = Polygon(top)
        if not q.is_valid or np.any(np.sum((np.roll(top, -1, 0) - top) * t, axis=1) * g < 0.23):
            continue
        if (q - draft).area > 0.125 * draft.area:
            continue
        section = s[abs(anchors.DELTA) <= 0.2]
        events.append(
            dict(
                i=i,
                distance=extend,
                old=float(section.max()),
                new=float(s[peak]),
                anchors=int(candidates.sum()),
                both=bool(all(convex)),
            )
        )
        moved = top
    return (Polygon(moved), events) if events else (draft, [])


def constrained(p, draft, x, g, clf, index):
    """Conserve the learned perimeter budget. Use geometry only where the baseline is jagged."""
    if (
        not p.interiors
        and count(draft) < count(p)
        and regular(p) < 0.95
        and regular(draft) > 0.999
    ):
        features = anchors.features(x, draft, g)
        score = anchors.likelihood(clf, features[index])
        return lock(p, draft, g, score)
    return draft, []
