"""Estimate a reversible map-to-photo translation from the outer roof alone."""

import cv2
import numpy as np
from shapely.geometry.polygon import orient

from .intersecting_pitch_evidence import units


def profiles(photo, roof, g):
    # Split the perimeter into independent observation strips. A partially
    # hidden eave may carry useful colour at just one end.
    ring = np.asarray(orient(roof.simplify(0.12 / g), sign=1.0).exterior.coords)
    points = []
    normal = []
    sides = []
    lengths = []
    for side, (a, b) in enumerate(zip(ring[:-1], ring[1:], strict=True)):
        length = np.linalg.norm(a - b) * g
        if length < 1.42:
            continue
        n = max(1, int(length / 2.65))
        along = (np.arange(n)[:, None] + np.linspace(0.12, 0.88, 11)) / n
        points.extend(a + (b - a) * along[..., None])
        normal.extend([units(b - a)[::-1] * [-1, 1]] * n)
        lengths.extend([length / n] * n)
        sides.extend([side] * n)
    if len(normal) < 5:
        return
    pts = np.array(points, dtype="f4")
    normal = np.array(normal, dtype="f4")
    rgb = np.asarray(photo.convert("RGB"))
    step = min(0.06, g / 2)
    radius = int(1.95 / step)
    offsets = np.arange(-radius, radius + 1, dtype="f4") * step
    sites = pts[:, None] + normal[:, None, None] * (offsets[None, :, None, None] / g)

    def sample(k):
        a = sites + normal[:, None, None] * np.float32(k / g)
        return (
            cv2.remap(
                rgb, a.reshape(-1, 11, 2), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            .reshape(*sites.shape[:-1], 3)
            .astype("f4")
        )

    band = max(g, 0.13)
    outside = sample(-band)
    inside = sample(band)
    shoulder = sample(2.8 * band)
    edge = inside - outside

    # Do not let bright foliage, the return of a cast shadow or one
    # high-contrast strip determine the translation of the entire object.
    def leaf(p):
        return (p[..., 1] > 1.07 * p[..., 0] + 5) & (p[..., 1] > 1.035 * p[..., 2] + 3)

    valid = ~(leaf(inside) | leaf(shoulder))
    contrast = np.mean(abs(edge), axis=3)
    direction = np.mean(abs((np.clip(edge, -60, 60) * valid[..., None]).mean(2)), axis=2)
    sharp = np.mean(np.minimum(contrast, 60) * valid, axis=2)
    surface = np.minimum(1, np.mean(np.abs(inside - shoulder), axis=(2, 3)) / 50)
    power = (0.7 * direction + 0.3 * sharp) * (1 - 0.42 * surface)
    response = np.tanh(power / 35)
    return np.array(sides), normal, np.array(lengths), offsets, response


def locate(photo, roof, g, *, audit=None):
    if not 0.04 <= g <= 0.35 or not roof.is_valid:
        return
    result = profiles(photo, roof, g)
    if result is None:
        return
    sides, normal, length, offsets, response = result
    scale = offsets[1] - offsets[0]
    u = np.arange(-1.8, 1.81, 0.06, dtype="f4")
    shifts = np.stack(np.meshgrid(u, u), axis=-1).reshape(-1, 2)
    radius = np.linalg.norm(shifts, axis=1)
    shifts = shifts[radius <= 1.82]
    radius = np.linalg.norm(shifts, axis=1)
    at = np.rint((normal @ shifts.T - offsets[0]) / scale).astype(int)
    scores = np.take_along_axis(response, at, axis=1)
    weight = np.minimum(length, 3.4)
    # Cap the total influence of any one facade.
    weight /= np.maximum(1, np.bincount(sides, weights=weight)[sides] / 9.0)
    votes = weight[:, None] * scores
    utility = np.sum(votes, axis=0) / weight.sum() - 0.026 * radius
    zero = radius.argmin()
    best = utility.argmax()
    shift = shifts[best]
    gain = scores[:, best] - scores[:, zero]
    good = (scores[:, best] > 0.42) & (scores[:, best] >= response.max(1) - 0.21)
    support = normal[good]
    # Fit alternating spatial blocks again. This checks spatially distinct
    # evidence instead of reusing adjacent samples on one long edge.
    even = np.arange(len(weight)) % 2 == 0

    def check(take):
        score = votes[take].sum(0) / weight[take].sum() - 0.026 * radius
        close = np.linalg.norm(shifts - shift, axis=1) < 0.32
        return float(np.max(score) - np.max(score[close]))

    checks = max(check(even), check(~even))
    disagreement = float(
        np.max(utility[np.linalg.norm(shifts - shift, axis=1) > 0.45]) - utility[best]
    )
    confidence = np.linalg.eigvalsh(support.T @ support)[0]
    info = dict(
        offset=(shift / g).round(4).tolist(),
        metres=shift.round(4).tolist(),
        before=round(float(votes[:, zero].sum() / weight.sum()), 4),
        after=round(float(votes[:, best].sum() / weight.sum()), 4),
        supported=int(good.sum()),
        strips=len(weight),
        edges=len(np.unique(sides[good])),
        independent=float(confidence),
        disagreement=disagreement,
        heldOutGap=checks,
    )
    if audit is not None:
        audit.update(
            info,
            side=sides,
            normal=normal,
            good=good,
            gain=gain,
            peak=offsets[response.argmax(1)],
            strength=response.max(1),
        )
    if (
        radius[best] < max(0.17, g)
        or info["after"] < 0.36
        or info["after"] - info["before"] < 0.085
        or good.sum() < max(5, len(weight) * 0.38)
        or info["edges"] < 3
        or confidence < 1.5
        or checks > 0.065
        or disagreement > -0.012
    ):
        return
    return info
