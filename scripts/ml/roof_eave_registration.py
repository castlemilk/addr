"""Check a near-rectangular upper roof against both pairs of visible eaves.

A rigid correction is only a proposed transform between the footprint frame and
the photo frame. The source geometry and the evaluation reference never move.
"""

import cv2
import numpy as np
from shapely.affinity import translate


def axis_profile(photo, a, b, inward, g):
    # Score the interior of the eave in two independent halves. Keep sign
    # within each half. A bright path can border a dark roof or vice versa.
    along = np.linspace(0.08, 0.92, 64)
    mid = a + along[:, None] * (b - a)
    offset = np.arange(-int(1.9 / g) * 2, int(1.9 / g) * 2 + 1) * 0.5
    uv = mid[None] + offset[:, None, None] * inward
    pad = 0.16 / g
    h, w = photo.shape[:2]
    if uv.min() <= pad or np.any(uv.max((0, 1)) > np.array([w, h]) - 1 - pad):
        return None
    dark, light = [
        cv2.remap(photo, (uv + side * pad * inward).astype("f4"), None, cv2.INTER_LINEAR).astype(
            "f4"
        )
        for side in (-1, 1)
    ]
    delta = (light - dark).reshape(len(uv), 2, -1, 3)
    signal = np.clip(delta, -50, 50)
    power = abs(signal.mean(2)).mean(-1)
    weighted = power * 0.65 + abs(signal).mean((2, 3)) * 0.35
    score = weighted.mean(1) * 0.55 + weighted.min(1) * 0.45
    return offset, score, weighted


def fit(im, upper, g):
    if not upper.is_valid or upper.geom_type != "Polygon" or not 0.035 <= g <= 0.25:
        return None
    rectangle = upper.minimum_rotated_rectangle
    if rectangle.area <= 0 or upper.area / rectangle.area < 0.975:
        return None
    rim = np.array(rectangle.exterior.coords)[:-1]
    centre = rim.mean(0)
    image = np.asarray(im.convert("RGB"))
    delta = np.zeros(2)
    checks = []
    for i in (0, 1):
        a, b = rim[i], rim[i + 1]
        if np.linalg.norm(a - b) * g < 4:
            return None
        n = centre - 0.5 * (a + b)
        n = n / np.linalg.norm(n)
        pair = [axis_profile(image, rim[j], rim[(j + 1) % 4], n, g) for j in (i, i + 2)]
        if any(p is None for p in pair):
            return None
        off = pair[0][0]
        scores = np.stack([p[1] for p in pair])
        joint = scores.mean(0) * 0.5 + scores.min(0) * 0.5 - 0.75 * g * abs(off)
        best = int(joint.argmax())
        zero = len(off) // 2
        # A parallel road or a shadow can be stronger on one side.
        # Require the global maximum on at least one side, plus a strong
        # local peak at the jointly supported offset on the other.
        peaks = off[scores.argmax(1)]
        window = abs(off - off[best]) * g <= 0.3
        shifts = off[window][scores[:, window].argmax(1)]
        # A supported opposite side must move with this side. Never
        # shorten a pitch by sliding the shadow-facing edge on its own.
        if (
            np.min(abs(peaks - off[best])) * g > 0.30
            or np.any(scores[:, best] < 0.60 * scores.max(1))
            or scores[:, best].min() < 13
            or min(p[2][best].min() for p in pair) < 9
            or np.any(scores[:, best] + 1 < scores[:, zero])
        ):
            return None
        if abs(off[best]) * g > 0.2 and np.min(scores[:, best] - scores[:, zero]) < 5:
            return None
        delta += n * off[best]
        checks.append(
            dict(
                normal=n.tolist(),
                pixels=float(off[best]),
                globalPeaks=peaks.tolist(),
                peaks=shifts.tolist(),
                evidenceBefore=scores[:, zero].tolist(),
                evidenceAfter=scores[:, best].tolist(),
            )
        )
    if not 0.40 <= np.linalg.norm(delta) * g <= 1.85:
        return None
    return dict(shift=delta.tolist(), checks=checks, reviewOnly=True)


def paired(upper, photos, g):
    if len(photos) < 2:
        raise ValueError("Two registered captures required")
    if len({p.size for p in photos}) != 1 or np.array_equal(photos[0], photos[1]):
        raise ValueError("Use distinct captures on the same pixel grid")
    fits = [fit(p, upper, g) for p in photos]
    if any(f is None for f in fits):
        return None
    shifts = np.array([f["shift"] for f in fits])
    if np.linalg.norm(np.ptp(shifts, axis=0)) * g > 0.22:
        return None
    step = np.median(shifts, axis=0)
    projected = translate(upper, *step)
    return dict(
        shift=step.tolist(),
        ring=list(projected.exterior.coords),
        holes=[list(h.coords) for h in projected.interiors],
        captures=fits,
        reviewOnly=True,
    )
