"""Estimate parallel positions of straight sides and intersect them on a closed ring.

All arrays are in the native photo frame. Search radii and support distances are in metres.
No address, edit, test role or mask prompt is a feature.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from shapely import Polygon

from .roof_corner_anchors import spans

STEP = 0.12
MID = 18
SEARCH = np.arange(-MID, MID + 1) * STEP
PROBES = 19
TAIL = 9


def image_data(rgb):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected a native RGB image")
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype("f")
    lab[:, :, 0] *= 0.55
    green = rgb[:, :, 1].astype("f") - 0.5 * (rgb[:, :, 0].astype("f") + rgb[:, :, 2])
    return np.dstack((lab, np.clip(green / 18, 0, 1)))


def strip(data, v, t, n, length, g):
    """Sample through the eave and past each end. Input offsets are never included in features."""
    base = (
        v[:, None]
        + np.linspace(0.07, 0.93, PROBES)[None, :, None] * length[:, None, None] * t[:, None]
    )
    off = np.arange(-MID - TAIL, MID + TAIL + 1) * STEP / g
    pts = base[:, None] + off[None, :, None, None] * n[:, None, None]
    pixels = cv2.remap(
        data,
        pts.reshape(-1, PROBES, 2).astype("f"),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).reshape(len(v), len(off), PROBES, 4)

    def get(k):
        return pixels[:, TAIL + k : TAIL + k + len(SEARCH)]

    # Use multiple scales so fascia, dark shadows and gradual material changes differ.
    x = get(0)
    feats = []
    for r in (1, 3, 7):
        a, b = get(-r), get(r)
        diff = b[..., :3] - a[..., :3]
        d = np.linalg.norm(diff, axis=3)
        consistent = np.linalg.norm(diff.mean(2), axis=2)
        feats.extend(
            [
                d.mean(2),
                d.std(2),
                consistent,
                consistent / (2 + d.mean(2)),
                (d > 11).mean(2),
                diff[..., 0].mean(2),
                d[:, :, :6].mean(2),
                d[:, :, 6:13].mean(2),
                d[:, :, 13:].mean(2),
                np.minimum(d[:, :, :6].mean(2), d[:, :, 13:].mean(2)),
            ]
        )
        if r == 1:
            evidence = d
    for a in [get(-4), get(4), x]:
        feats.extend(
            [
                a[..., 0].mean(2),
                a[..., 0].std(2),
                a[..., 3].mean(2),
                (a[..., 0] < 31).mean(2),
                np.linalg.norm(np.diff(a[..., :3], axis=2), axis=3).mean(2),
            ]
        )
    for jump in (-6, -3, -1, 1, 3, 6):
        grad = get(jump + 1)[..., :3] - get(jump - 1)[..., :3]
        strength = np.linalg.norm(grad, axis=3)
        feats.extend(
            [strength.mean(2), np.linalg.norm(grad.mean(2), axis=2), (strength > evidence).mean(2)]
        )
    return np.stack(feats, axis=-1).astype("f"), evidence


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


@dataclass
class Ring:
    p: Polygon
    g: float
    v: np.ndarray
    t: np.ndarray
    n: np.ndarray
    length: np.ndarray
    det: np.ndarray

    @classmethod
    def make(cls, p, g):
        if not np.isfinite(g) or g <= 0 or p.geom_type != "Polygon" or p.is_empty or not p.is_valid:
            raise ValueError("Invalid footprint or scale")
        v, t, n, d = spans(p)
        det = cross(np.roll(t, 1, 0), t)
        return cls(p, g, v, t, n, d, det)

    @property
    def eligible(self):
        return (
            3 <= len(self.v) <= 32
            and np.min(self.length) * self.g > 0.40
            and np.min(abs(self.det)) > 0.32
        )

    @property
    def mobile(self):
        stable = abs(self.det) > 0.32
        return stable & np.roll(stable, -1) & (self.length * self.g > 0.65)

    def corners(self, prev, cur):
        # Each new corner satisfies both shifted line equations. Offsets use the outward normal.
        pads = (slice(None),) + (None,) * (prev.ndim - 1)
        n = self.n[pads]
        prior = np.roll(n, 1, 0)
        step = (prev[..., None] * n - cur[..., None] * prior) / np.where(
            abs(self.det) > 0.32, self.det, 1
        )[pads][..., None]
        return self.v[pads] + step[..., ::-1] * [1, -1] / self.g

    def move(self, offset, local=False):
        z = np.asarray(offset)
        if (
            (not local and not self.eligible)
            or z.shape != (len(self.v),)
            or not np.isfinite(z).all()
        ):
            return None
        if local and np.any(z[~self.mobile] != 0):
            return None
        v = self.corners(np.roll(z, 1), z)
        length = ((np.roll(v, -1, 0) - v) * self.t).sum(1)
        if np.any(
            length < np.maximum(np.minimum(0.36 / self.g, self.length * 0.96), 0.42 * self.length)
        ):
            return None
        q = Polygon(v, self.p.interiors)
        if not q.is_valid or q.area / self.p.area < 0.68 or q.area / self.p.area > 1.38:
            return None
        return q


def solve_cycle(unary, pairs):
    """Maximise a closed sequence. pairs[i,left,right] joins side i-1 to i, including the last corner."""
    count, width = unary.shape
    if (
        count < 3
        or pairs.shape != (count, width, width)
        or not np.isfinite(unary).all()
        or not np.isfinite(pairs).all()
    ):
        raise ValueError("Invalid cycle")
    best = np.full((width, width), -np.inf)
    np.fill_diagonal(best, unary[0])
    parents = []
    for i in range(1, count):
        scores = best[:, :, None] + pairs[i][None]
        parents.append(scores.argmax(1))
        best = scores.max(1) + unary[i]
    closed = best + pairs[0].T
    start, end = np.unravel_index(closed.argmax(), closed.shape)
    path = [end]
    for a in reversed(parents):
        path.append(a[start, path[-1]])
    if path[-1] != start:
        raise ValueError("Open ring")
    return np.array(path[::-1])


def intersection_support(data, r, idx, known=None):
    """Look just inside and beyond each proposed junction along *both* incident edges."""
    right = SEARCH[idx][:, None, :]
    left = np.roll(SEARCH[idx], 1, axis=0)[:, :, None]
    q = r.corners(left, right) if known is None else known[:, None, None, :]
    sides = []
    for prior in (False, True):
        normal = (np.roll(r.n, 1, axis=0) if prior else r.n)[:, None, None, None, :]
        run = (-np.roll(r.t, 1, axis=0) if prior else r.t)[:, None, None, None, :]
        d = np.array([0.23, 0.52, 0.89, -0.38, -0.67])
        pts = q[:, :, :, None, :] + run * d[None, None, None, :, None] / r.g

        def sample(sign, pts=pts, normal=normal, d=d):
            z = pts + normal * (sign * 0.145 / r.g)
            return cv2.remap(
                data,
                z.reshape(-1, len(d), 2).astype("f"),
                None,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).reshape(*z.shape[:-1], 4)

        inside = sample(-1)
        outside = sample(1)
        strength = np.clip(np.linalg.norm(inside[..., :3] - outside[..., :3], axis=-1) / 27, 0, 1)
        reliable = 1 - 0.75 * inside[..., 3].mean(-1)
        sides.append((strength[..., :3].mean(-1) - 0.48 * strength[..., 3:].mean(-1)) * reliable)
    return 0.6 * np.minimum(*sides) + 0.2 * (sides[0] + sides[1])


def common_motion(r, confidence, wt):
    # The same estimator can try a rigid registration before changing any corners.
    d = SEARCH[2:-2]
    xy = np.stack(np.meshgrid(d, d), axis=-1).reshape(-1, 2)
    z = r.n @ xy.T
    bins = np.clip(z / STEP + MID, 0, len(SEARCH) - 1.001)
    i = bins.astype(int)
    val = np.take_along_axis(confidence, i, axis=1) * (1 - bins + i) + np.take_along_axis(
        confidence, i + 1, axis=1
    ) * (bins - i)
    radius = np.linalg.norm(xy, axis=1)
    score = (wt[:, None] * val).sum(0) / wt.sum() - 0.022 * radius
    score[radius > 1.97] = -np.inf
    b = int(np.argmax(score))
    return z[:, b], xy[b]


@dataclass
class Fit:
    kind: str
    shape: Polygon
    offsets: list
    quality: dict


def alternatives(p, data, g, net):
    r = Ring.make(p, g)
    if len(r.v) > 80 or np.min(r.length) < 1e-6:
        return [], "unstable ring"
    h, w = data.shape[:2]
    left, t, rr, b = p.bounds
    if min(left, t, w - rr, h - b) * g < 0.55:
        return [], "clipped"
    x, grad = strip(data, r.v, r.t, r.n, r.length, g)
    if not np.isfinite(x).all():
        raise ValueError("Invalid profile")
    conf = np.clip(net.predict(x.reshape(-1, x.shape[-1])).reshape(len(r.v), -1), 0, 1)
    # Sub-pixel smoothing across neighbouring bins, without changing the photo.
    conf = 0.64 * conf + 0.18 * (np.roll(conf, 1, 1) + np.roll(conf, -1, 1))
    conf[:, [0, -1]] = 0
    strength = np.sqrt(np.clip(r.length * g / 6, 0.15, 2.5))
    rigid, shift = common_motion(r, conf, strength)
    score = conf * strength[:, None]
    n = len(r.v)
    axis = np.arange(n)
    local = score - 0.045 * abs(SEARCH)[None, :]
    peaks = np.argmax(local, axis=1)
    places = np.argsort(-local, axis=1)[:, :7]
    bank = np.column_stack((np.full(n, MID), places, np.rint(rigid / STEP).astype(int) + MID))
    bank[~r.mobile, :] = MID
    peaks[~r.mobile] = MID
    offsets = SEARCH[bank]
    corner = intersection_support(data, r, bank)
    old = conf[:, MID]
    current = score[axis[:, None], bank]
    distance = abs(offsets)
    base = np.sqrt(distance)

    def fit(junction, keep, reg):
        unary = current - keep * (0.5 * distance + 0.5 * base) - reg * abs(offsets - rigid[:, None])
        choice = solve_cycle(unary, corner * junction)
        return offsets[axis, choice]

    layouts = [
        ("rigid", rigid),
        ("independent", SEARCH[peaks]),
        ("connected", fit(0.38, 0.06, 0.025)),
        ("stable", fit(0.29, 0.165, 0.018)),
        ("anchor", fit(0.20, 0.065, 0.16)),
        ("corners", fit(0.65, 0.105, 0.015)),
    ]
    # A single supported side may be wrong even if moving the whole ring is harmful.
    confidence = local[axis, peaks] - local[:, MID]
    for i in np.argsort(-confidence)[:3]:
        off = np.zeros(n)
        off[i] = SEARCH[peaks[i]]
        if abs(off[i]) >= 0.24:
            layouts.append(("side", off))
    picked = []
    for name, off in layouts:
        if np.max(abs(off)) < 0.1:
            continue
        if name == "rigid":
            if p.interiors:
                continue
            q = Polygon(r.v + shift / g)
        else:
            q = r.move(off, local=True)
        if q is None:
            continue
        x0, y0, x1, y1 = q.bounds
        if min(x0, y0, w - x1, h - y1) * g < 0.42:
            continue
        bins = np.rint(off / STEP).astype(int) + MID
        j = abs(bank - bins[:, None]).argmin(1)
        incoming = np.roll(j, 1)
        agree = corner[axis, incoming, j]
        if name == "rigid":
            agree = intersection_support(data, r, bank, r.v + shift / g)[:, 0, 0]
        use = abs(off) > 0.07
        supported = use | np.roll(use, 1)
        after = conf[axis, bins]
        change = after - old
        match = grad[axis, bins]
        original = grad[:, MID]
        sc = np.sum(strength * change) / np.sum(strength)
        core = abs(off) > 0.25
        quality = dict(
            before=float(old.mean()),
            after=float(after.mean()),
            lift=float(sc),
            worst=float(change.min()),
            best=float(change.max()),
            stable=float(np.mean(~use)),
            strong=float(np.mean(after[use] > 0.48)),
            weak=float(np.mean(after[use] < 0.20)),
            travelled=float(abs(off).max()),
            motion=float(np.linalg.norm(shift)),
            moved=float(abs(off).mean()),
            rigidError=float(abs(off - rigid).mean()),
            amount=float(abs(q.area / p.area - 1)),
            corners=float(agree[supported].mean()),
            cornerGain=float((agree - corner[:, 0, 0])[supported].mean()),
            weakEnd=float(agree[supported].min()),
            sides=float(np.mean(core)),
            lost=float(np.mean((change < -0.11) & use)),
            photo=float(np.mean(match[use] > 12)),
            across=float(np.mean(match[use] > 12) - np.mean(original[use] > 12)),
            movedFrom=float(old[use].mean()),
            movedTo=float(after[use].mean()),
            effect=float(change[use].mean()),
            edgeMin=float(after[use].min()),
            first=float(min(match[use, :6].mean(), match[use, -6:].mean())),
            tilt=float(abs(r.det).min()),
            count=n,
        )
        picked.append(Fit(name, q, off.tolist(), quality))
    return picked, ("" if picked else "no valid movement")
