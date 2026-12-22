"""Distinguish the shadow at two abutting gable ends from a drainage valley."""

import json
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import combinations

import numpy as np
from scipy.ndimage import map_coordinates
from shapely.affinity import affine_transform
from shapely.geometry import LineString

from . import roof_fold_junctions as earlier
from . import roof_gable_ends
from . import roof_valley_weights as weighted

VERSIONS = {
    earlier.VERSION: "gable-checked-folds-v23.1",
    weighted.VERSION: "gable-checked-valleys-v24.1",
}
REGISTRATION = earlier.REGISTRATION.with_name("gable-abutments-v1.json")


@dataclass
class Ends:
    origin: np.ndarray
    across: np.ndarray
    along: np.ndarray
    span: float
    ridges: tuple
    tips: tuple
    bearings: tuple

    def local(self, points):
        delta = points - self.origin
        return np.stack((delta @ self.across, delta @ self.along), axis=-1)

    def world(self, x, y):
        return (
            self.origin
            + np.asarray(x)[..., None] * self.across
            + np.asarray(y)[..., None] * self.along
        )


def facing_ends(layer, g):
    ridges = [
        (r["id"], np.asarray(r["points"], float) * g)
        for r in layer["lines"]
        if r["kind"] == "ridge"
    ]
    for (aid, a), (bid, b) in combinations(ridges, 2):
        i, j = np.unravel_index(np.argmin(np.linalg.norm(a[:, None] - b, axis=-1)), (2, 2))
        u, length = earlier.geometry.unit(a[[i, 1 - i]])
        v, other = earlier.geometry.unit(b[[j, 1 - j]])
        if min(length, other) < 3.0 or u @ v > -0.966:
            continue
        along = (v - u) / np.linalg.norm(v - u)
        across = earlier.geometry.perpendicular(along)
        gap = b[j] - a[i]
        across *= np.sign(gap @ across)
        span = float(gap @ across)
        if 1.15 <= span <= 7.0 and abs(gap @ along) <= min(1.45, 0.42 * span + 0.2):
            yield Ends((a[i] + b[j]) / 2, across, along, span, (aid, bid), (a[i], b[j]), (u, v))


def at_x(line, x):
    return line[0, 1] + (x - line[0, 0]) * (line[1, 1] - line[0, 1]) / (line[1, 0] - line[0, 0])


def overlaps(p, lo, hi):
    return min(p[1, 0], hi) - max(p[0, 0], lo)


def crosses_ends(line, span):
    width = np.ptp(line[:, 0])
    return (
        width >= 1.1
        and np.ptp(line[:, 1]) <= 0.68 * width
        and overlaps(line, -span / 2, span / 2) >= 0.62 * span
        and max(abs(at_x(line, np.array([-0.32, 0.32]) * span))) <= 1.35
    )


class Aerial:
    def __init__(self, photo, roof, g, original):
        self.source = original if original is not None else photo
        self.scale = self.source.width / photo.width
        if self.scale < 1 or abs(self.source.height / photo.height - self.scale) > 1e-6:
            raise ValueError("A gable comparison requires the same registered source extent")
        self.roof, self.g = roof, g

    @cached_property
    def lines(self):
        s = self.scale
        ring = affine_transform(self.roof, [s, 0, 0, s, (s - 1) / 2, (s - 1) / 2])
        p, _ = earlier.fold_retrace.extract(self.source, ring, self.g / s)
        return ((p + 0.5) / s - 0.5) * self.g

    @cached_property
    def grey(self):
        return np.asarray(self.source.convert("L"), dtype=np.float32)

    def sample(self, xy):
        pixels = (xy / self.g + 0.5) * self.scale - 0.5
        return map_coordinates(self.grey, pixels.T[::-1], order=1, mode="constant", cval=np.nan)


def shadow_band(image, ends, boundary, shadow, candidate):
    lo = max(boundary[0, 0], shadow[0, 0], candidate[0, 0])
    hi = min(boundary[1, 0], shadow[1, 0], candidate[1, 0])
    if hi - lo < max(0.9, ends.span * 0.36):
        return None
    x = np.linspace(lo, hi, 13)
    edge, dark_edge = at_x(boundary, x), at_x(shadow, x)
    if max(abs(dark_edge - at_x(candidate, x))) > 0.42:
        return None
    gap = dark_edge - edge
    select = (abs(gap) >= max(0.24, 2 * image.g / image.scale)) & (abs(gap) <= 1.8)
    if select.sum() < 5 or np.ptp(x[select]) < 0.65 or np.ptp(gap) < 0.24:
        return None
    x, edge, gap = x[select], edge[select], gap[select]
    normal = np.sign(gap)
    inside = image.sample(ends.world(x, edge + 0.5 * gap))
    flank = np.minimum(
        image.sample(ends.world(x, edge - 0.32 * normal)),
        image.sample(ends.world(x, edge + gap + 0.32 * normal)),
    )
    contrast = flank - inside
    if not np.isfinite(contrast).all():
        return None
    clear = (contrast >= 16) & (inside <= 0.78 * flank)
    if clear.mean() < 0.72 or np.count_nonzero(clear) < 5:
        return None
    return dict(
        darkSamples=int(clear.sum()),
        samples=len(clear),
        contrast=round(float(np.median(contrast)), 2),
    )


def optical_join(image, ends, candidate):
    local = ends.local(image.lines)
    ordered = np.where((local[:, 0, 0] <= local[:, 1, 0])[:, None, None], local, local[:, ::-1])
    width, height = np.ptp(ordered, axis=1).T
    # Both crests must be visible to their gable ends. An outline inset alone
    # cannot tell whether two sections meet end to end or share a valley.
    for tip, direction in zip(ends.tips, ends.bearings, strict=True):
        rel = image.lines - tip
        inward = rel @ direction
        lateral = rel @ earlier.geometry.perpendicular(direction)
        length = np.ptp(inward, axis=1)
        seen = (
            (length >= 2.0)
            & (np.ptp(lateral, axis=1) <= 0.20 * length)
            & (np.max(abs(lateral), axis=1) <= 0.65)
        )
        if not (
            seen
            & (np.min(inward, axis=1) >= -0.95)
            & (np.min(inward, axis=1) <= 0.95)
            & (np.max(inward, axis=1) >= 1.8)
        ).any():
            return None
    half = ends.span / 2
    for boundary in ordered[(width >= 0.88 * ends.span) & (height <= 0.21 * width)]:
        lo, hi = max(-half, boundary[0, 0]), min(half, boundary[1, 0])
        if hi - lo < 0.86 * ends.span or max(abs(at_x(boundary, np.array([lo, hi])))) > 0.85:
            continue
        if min(boundary[0, 0] + half, half - boundary[1, 0]) > -0.25:
            continue
        for shadow in ordered[(width >= 1.25) & (height <= 0.7 * width)]:
            contrast = shadow_band(image, ends, boundary, shadow, candidate)
            if contrast is not None:
                x = np.array([lo, hi])
                return ends.world(x, at_x(boundary, x)), contrast
    return None


def face(x, y, z, select, span):
    x, y, z = x[select], y[select], z[select]
    if (
        len(z) < 12
        or min(np.count_nonzero(x < -0.18 * span), np.count_nonzero(x > 0.18 * span)) < 3
    ):
        return None
    a = np.column_stack([np.ones(len(z)), x, y])
    w, _, rank, _ = np.linalg.lstsq(a, z, rcond=None)
    if rank < 3:
        return None
    residual = abs(z - a @ w)
    keep = residual <= max(0.065, 2.5 * np.median(residual))
    if keep.sum() < 10:
        return None
    w, _, rank, _ = np.linalg.lstsq(a[keep], z[keep], rcond=None)
    if rank == 3 and np.quantile(abs(z - a @ w), 0.75) <= 0.11 and abs(w[2]) <= 0.16:
        return w
    return None


def height_step(xyz, ends, p):
    # The two independent transverse pitches must face across the gap.
    # Verify a height step at one common cut, using points outside the fit strips.
    x, y = ends.local(xyz[:, :2]).T
    near = (abs(x) <= 0.53 * ends.span) & (abs(y) <= 3.0)
    x, y, z = x[near], y[near], xyz[near, 2]
    a, b = (face(x, y, z, (sign * y >= 1.80) & (sign * y <= 3.0), ends.span) for sign in (-1, 1))
    if a is None or b is None or a[1] > -0.15 or b[1] < 0.15:
        return None
    section = earlier.planes.fit(xyz, p, width=1.16, search=0.56)
    if (
        section
        and min(-section.left, section.right) > 0.13
        and section.gain >= 0.035
        and section.residual < 0.10
        and earlier.stations_for_trough(xyz, p, section)
    ):
        return None
    best = None
    for cut in np.arange(-1.15, 1.16, 0.1):
        jumps = []
        for cross in np.array([-0.42, -0.20, 0.20, 0.42]) * ends.span:
            band = abs(x - cross) <= min(0.28, 0.105 * ends.span)
            observed = []
            for sign, w in ((-1, a), (1, b)):
                select = (
                    band & (sign * (y - cut) >= 0.12) & (sign * (y - cut) <= 0.88) & (abs(y) < 1.80)
                )
                if np.count_nonzero(select) < 3:
                    break
                h = z[select] - w[1] * (x[select] - cross) - w[2] * (y[select] - cut)
                estimate = w @ [1, cross, cut]
                if np.quantile(abs(h - estimate), 0.70) > 0.14:
                    break
                observed.append(float(np.median(h)))
            if len(observed) == 2 and abs(observed[1] - observed[0]) >= 0.23:
                jumps.append((cross, observed[1] - observed[0]))
        if len(jumps) >= 2 and jumps[-1][0] - jumps[0][0] >= 0.52:
            rank = (len(jumps), sum(abs(d) for _, d in jumps), -abs(cut))
            if best is None or rank > best[0]:
                best = (
                    rank,
                    dict(
                        crossSlopes=[round(float(a[1]), 3), round(float(b[1]), 3)],
                        stepsM=[round(d, 3) for _, d in jumps],
                        measuredAtM=[round(float(v), 3) for v, _ in jumps],
                        axisOffsetM=round(float(cut), 3),
                    ),
                )
    return best[1] if best else None


def check(layer, image, xyz):
    protected = weighted.pending(layer)
    for edit in layer.get("junctionEdits", []):
        for row in edit.get("lines", []):
            updated = row.get("after") or {}
            if updated.get("kind") == "valley":
                protected.add(updated["id"])
    targets = [
        r
        for r in layer["lines"]
        if r["kind"] == "valley"
        and r.get("source") in weighted.VALLEY_SOURCES | {"weightedValley"}
        and not r.get("typeSource")
        and r.get("positionSource") in (None, "weightedValleyExtension")
        and r["id"] not in protected
    ]
    removed = set()
    joins = {}
    for ends in facing_ends(layer, image.g) if targets else ():
        for r in targets:
            if r["id"] in removed:
                continue
            p = np.asarray(r["points"], float) * image.g
            candidate = ends.local(p)
            candidate = candidate[np.argsort(candidate[:, 0])]
            if not crosses_ends(candidate, ends.span):
                continue
            evidence = optical_join(image, ends, candidate)
            if evidence is None:
                continue
            interface, shadow = evidence
            if not image.roof.buffer(0.01 / image.g).covers(LineString(interface / image.g)):
                continue
            heights = None
            if xyz is not None and len(xyz):
                heights = height_step(xyz, ends, p)
                if heights is None:
                    continue
            removed.add(r["id"])
            entry = joins.setdefault(
                ends.ridges,
                dict(
                    kind="gable_abutment",
                    ridges=list(ends.ridges),
                    visibleJoinPoints=(interface / image.g).round(4).tolist(),
                    removedValleys=[],
                    evidence="aerial_and_heights" if heights else "aerial_review",
                    ridgeOffsetM=round(ends.span, 3),
                    height=heights,
                ),
            )
            entry["removedValleys"].append(dict(line=r, shadow=shadow))
    result = {
        **layer,
        "lines": [r for r in layer["lines"] if r["id"] not in removed],
        "gableAbutments": list(joins.values()),
    }
    if joins and xyz is not None and len(xyz):
        return roof_gable_ends.complete(result, image, xyz)
    return {**result, "gableEndEdits": []}


@lru_cache(maxsize=2)
def release(raw, code, end_code, baseline, weighted_card):
    card = json.loads(raw)
    if (
        card["code"] != code
        or card["gableEndsCode"] != end_code
        or card["parents"]
        != {
            earlier.VERSION: baseline,
            weighted.VERSION: weighted_card,
        }
    ):
        raise ValueError("Gable junction check differs from its frozen registration")
    return card


def apply(photo, roof, g, graph, xyz=None, original=None):
    card = release(
        REGISTRATION.read_bytes(),
        weighted.file_hash(__file__),
        weighted.file_hash(roof_gable_ends.__file__),
        weighted.file_hash(earlier.REGISTRATION),
        weighted.file_hash(weighted.REGISTRATION),
    )
    version = graph["version"]
    if version not in VERSIONS or graph["checkpointSha256"] != card["parents"][version]:
        raise ValueError("Expected a registered earlier roof drawing")
    image = Aerial(photo, roof, g, original)
    automatic = check(graph, image, xyz)
    review = check(graph["reviewCrests"], image, xyz)
    return {
        **automatic,
        "reviewCrests": review,
        "version": VERSIONS[version],
        "checkpointSha256": weighted.file_hash(REGISTRATION),
    }


def predict(photo, roof, g):
    base = earlier.parent.parent.predict(photo, roof, g)
    spans = earlier.parent.apply(photo, roof, g, base)
    return apply(photo, roof, g, earlier.apply(photo, roof, g, spans, original=photo))
