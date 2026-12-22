"""Photo and roof-graph measurements for local valley alignment and summit placement.

All public coordinates are original image pixels. Distances, search widths and offsets
are in metres, even when the aerial resolution changes.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import shapely

from . import direct_roof_crests as crests
from . import roof_seam_guard as parent

VALLEY_TYPES = (
    "original",
    "aligned",
    "first_half",
    "last_half",
    "corner_link",
    "pivot",
    "bridge",
    "bridge_fit",
)
VALLEY_FEATURES = (
    "length",
    "parent_length",
    "parent_score",
    "angle_change",
    "offset",
    "end_movement",
    "left_shift",
    "right_shift",
    "near_eave",
    "far_eave",
    "closest_node",
    "farthest_node",
    "ridge_distance",
    "hip_distance",
    "valley_field",
    "ridge_field",
    "hip_field",
    "valley_direction",
    "valley_midpoint",
    "apex_at_end",
    "native_gsd",
    *[
        s + "_" + t
        for s in ("fine", "medium", "wide")
        for t in ("contrast", "consistent", "strength", "weak", "centrality", "darkness")
    ],
    *VALLEY_TYPES,
)
APEX_TYPES = ("automatic", "review", "image_peak", "ridge_tip", "hip_tip", "junction")
APEX_FEATURES = (
    "apex_heat",
    "maximum_heat",
    "crest_heat",
    "eave_distance",
    "automatic_distance",
    "peak_score",
    "ridge_distance",
    "hip_distance",
    "valley_distance",
    "ridges_03",
    "hips_03",
    "ridges_08",
    "hips_08",
    "valleys_08",
    "junction_spread",
    "nearest_peak",
    *APEX_TYPES,
)


@dataclass
class Group:
    parent: object
    points: np.ndarray
    kinds: list
    features: np.ndarray
    review: object = None


class Photo:
    def __init__(self, im, roof, g):
        self.roof, self.g = roof, g
        pad = int(np.ceil(2 / g))
        lo = np.floor(roof.bounds[:2]).astype(int) - pad
        hi = np.ceil(roof.bounds[2:]).astype(int) + pad
        self.origin = lo
        rgb = np.asarray(im.crop((*lo, *hi)).convert("RGB"))
        self.grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        self.lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        self.chip, self.offset, self.step = crests.roof_chip(im, roof, g)
        engine = crests.registered(crests.REGISTRATION.read_bytes())[0]
        self.valleys, self.crests = crests.aligned_fields(self.chip, engine)
        self.peaks = crests.apex_points(self.crests, self.chip, self.offset, self.step, roof, g)
        corners = cv2.goodFeaturesToTrack(self.grey, 120, 0.022, max(1.5, 0.38 / g))
        self.corners = corners.reshape(-1, 2) + lo if corners is not None else np.empty((0, 2))

    def field(self, layer, pts):
        xy = ((pts - self.offset) / self.step - 0.5) / 2
        return sample(layer, xy)


def sample(img, xy):
    shape = xy.shape[:-1]
    pts = np.asarray(xy, dtype=np.float32).reshape(-1, 2)
    x, y = pts.T
    ix = np.clip(np.floor(x).astype(int), 0, img.shape[1] - 1)
    iy = np.clip(np.floor(y).astype(int), 0, img.shape[0] - 1)
    jx = np.minimum(ix + 1, img.shape[1] - 1)
    jy = np.minimum(iy + 1, img.shape[0] - 1)
    wx, wy = np.clip(x - ix, 0, 1), np.clip(y - iy, 0, 1)
    if img.ndim == 3:
        wx, wy = wx[:, None], wy[:, None]
    a = img[iy, ix] * (1 - wx) + img[iy, jx] * wx
    b = img[jy, ix] * (1 - wx) + img[jy, jx] * wx
    return (a * (1 - wy) + b * wy).reshape((*shape, *img.shape[2:]))


def tips(layer, kind=None, exclude=None):
    return np.asarray(
        [
            p
            for r in layer["lines"]
            if r["id"] != exclude and (kind is None or r["kind"] == kind)
            for p in r["points"]
        ],
        float,
    ).reshape(-1, 2)


def closest(p, nodes, g):
    if not len(nodes):
        return np.full(p.shape[:-1], 10.0)
    return np.minimum(10, np.linalg.norm(p[..., None, :] - nodes, axis=-1).min(-1) * g)


def vectors(p):
    v = np.diff(p, axis=-2)[..., 0, :]
    length = np.linalg.norm(v, axis=-1)
    u = v / np.maximum(length[..., None], 0.0001)
    return u, np.stack((-u[..., 1], u[..., 0]), axis=-1), length


def variants(photo, p):
    g = photo.g
    u, n, length = vectors(p)
    # Two ends can move independently. A rigid parallel offset cannot correct an angular error.
    offsets = np.array([-0.9, -0.50, -0.24, 0, 0.24, 0.50, 0.9]) / g
    left, right = np.meshgrid(offsets, offsets)
    ends = np.stack((p[0] + left.ravel()[:, None] * n, p[1] + right.ravel()[:, None] * n), axis=1)
    out, kinds = [p[None], ends], ["original"] + ["aligned"] * len(ends)
    projected = (photo.corners - p[0]) @ u
    lateral = abs((photo.corners - p[0]) @ n)
    # End the trace at an actual intensity corner in the photograph.
    for end in (0, 1):
        d = np.linalg.norm(photo.corners - p[end], axis=1) * g
        use = np.flatnonzero(d <= min(2.4, 0.45 * length * g + 0.4))
        use = sorted(use, key=lambda j: d[j])[:9]
        if not use:
            continue
        alt = np.repeat(p[None], len(use), axis=0)
        alt[:, end] = photo.corners[use]
        out.append(alt)
        kinds.extend(["corner_link"] * len(alt))
    if length * g >= 2.7:
        mid = p.mean(0)
        for j, point in enumerate(p):
            k = ("first_half", "last_half")[j]
            anchors = [
                p[0] + t * length * u + off / g * n
                for t in (0.38, 0.5, 0.62)
                for off in (-0.42, 0, 0.42)
            ]
            use = (projected > 0.26 * length) & (projected < 0.74 * length) & (lateral * g < 1.0)
            anchors.extend(sorted(photo.corners[use], key=lambda a: np.linalg.norm(a - mid))[:4])
            choices = np.array(
                [[point + off / g * n, a] for a in anchors for off in (-0.42, 0, 0.42)]
            )
            out.append(choices if j == 0 else choices[:, ::-1])
            kinds.extend([k] * len(choices))
    # Short roof steps can turn well away from the parent's coarse line. Search a
    # fan from either tip, allowing up to a metre of endpoint registration error.
    if length * g <= 6.0:
        pivot = []
        for j, at in enumerate(p):
            for angle in np.deg2rad((-54, -36, -18, 18, 36, 54)):
                direction = (1 - 2 * j) * (u * np.cos(angle) + n * np.sin(angle))
                for ahead in (-0.50, 0.35):
                    for side in (-0.48, 0, 0.48):
                        start = at + ahead / g * u + side / g * n
                        for factor in (0.74, 1.0, 1.16):
                            seg = [start, start + factor * length * direction]
                            pivot.append(seg if j == 0 else seg[::-1])
        out.append(np.array(pivot))
        kinds.extend(["pivot"] * len(pivot))
    near = np.linalg.norm(photo.corners - p.mean(0), axis=1) * g
    local = photo.corners[np.argsort(near)[:14]]
    if len(local) > 1:
        a, b = np.triu_indices(len(local), 1)
        seg = np.stack((local[a], local[b]), axis=1)
        v, _, segment_length = vectors(seg)
        angle = v @ u
        use = (
            (abs(angle) > 0.37)
            & (segment_length * g >= 0.9)
            & (segment_length * g <= max(2.6, length * g * 1.38))
            & (
                np.linalg.norm(seg.mean(1) - p.mean(0), axis=1) * g
                < min(2.0, 0.5 * length * g + 0.35)
            )
        )
        seg = np.where((angle[use] < 0)[:, None, None], seg[use, ::-1], seg[use])
        out.append(seg)
        kinds.extend(["corner_link"] * len(seg))
    coords = np.concatenate(out)
    _, i = np.unique(coords.round(2).reshape(-1, 4), axis=0, return_index=True)
    i.sort()
    ok = shapely.covers(photo.roof.buffer(0.20 / g), shapely.linestrings(coords[i]))
    i = i[ok | (i == 0)]
    return coords[i], [kinds[j] for j in i]


def line_group(photo, layer, row, points, kinds, review=None):
    p, g = np.asarray(row["points"]), photo.g
    u, n, span = vectors(points)
    v, base_n, base_len = vectors(p)
    s = np.linspace(0.08, 0.92, 11)
    along = points[:, :1] + np.diff(points, axis=1) * s[None, :, None]

    def field_mean(layer):
        return photo.field(layer, along).mean(1)

    ang = np.abs(u @ v)
    end = (points - p) * g
    dist = np.linalg.norm(end, axis=2)
    eave = (
        shapely.distance(shapely.points(points.reshape(-1, 2)), photo.roof.boundary).reshape(-1, 2)
        * g
    )
    nodes = closest(points, tips(layer, exclude=row["id"]), g)
    orientation = (u[:, 0] ** 2 - u[:, 1] ** 2) * field_mean(photo.valleys[3]) + 2 * u[:, 0] * u[
        :, 1
    ] * field_mean(photo.valleys[4])
    feats = [
        span * g,
        np.full(len(u), base_len * g),
        np.full(len(u), row.get("score", 0)),
        ang,
        abs((end @ base_n).mean(1)),
        dist.mean(1),
        abs((end @ v)[:, 0]),
        abs((end @ v)[:, 1]),
        eave.min(1),
        eave.max(1),
        nodes.min(1),
        nodes.max(1),
        closest(points, tips(layer, "ridge"), g).min(1),
        closest(points, tips(layer, "hip"), g).min(1),
        field_mean(photo.valleys[1]),
        field_mean(photo.crests[1]),
        field_mean(photo.crests[9]),
        orientation,
        photo.field(photo.valleys[0], points.mean(1)),
        photo.field(photo.crests[16], points).max(1),
        np.full(len(u), g),
    ]
    center = sample(photo.lab, along - photo.origin)
    for width in (0.18, 0.40, 0.75):
        step = width / g * n[:, None, :]
        a, b = (sample(photo.lab, along - photo.origin + sign * step) for sign in (-1, 1))
        delta = a - b
        strength = np.linalg.norm(delta, axis=2)
        da, db = (np.linalg.norm(x - center, axis=2) for x in (a, b))
        feats.extend(
            [
                abs(delta[:, :, 0].mean(1)),
                np.linalg.norm(delta.mean(1), axis=1),
                strength.mean(1),
                np.quantile(strength, 0.2, axis=1),
                (abs(da - db) / (da + db + 1)).mean(1),
                ((a[:, :, 0] + b[:, :, 0]) * 0.5 - center[:, :, 0]).mean(1),
            ]
        )
    feats.extend((np.array(kinds) == k).astype(float) for k in VALLEY_TYPES)
    return Group(row, points, kinds, np.stack(feats, axis=1).astype(np.float32), review)


def valley_groups(photo, layers):
    layer = layers["automatic"]
    locks = parent.parent.geometry.guard.pending(layer)
    groups = []
    for r in layer["lines"]:
        if parent.parent.protected(r, locks):
            continue
        p, k = variants(photo, np.asarray(r["points"]))
        groups.append(line_group(photo, layer, r, p, k))
    # A short connector can be absent even when both adjoining valleys were drawn.
    # Keep the ordered pair of source tips so the decoder can enforce a shared endpoint.
    available = [
        r for r in layer["lines"] if r["kind"] == "valley" and not parent.parent.protected(r, locks)
    ]
    for i, a in enumerate(available):
        for b in available[i + 1 :]:
            pa, pb = np.asarray(a["points"]), np.asarray(b["points"])
            distances = np.linalg.norm(pa[:, None] - pb, axis=2) * photo.g
            ia, ib = np.unravel_index(distances.argmin(), distances.shape)
            if not 0.72 <= distances[ia, ib] <= 3.4:
                continue
            arc = np.array([pa[ia], pb[ib]])
            if not photo.roof.buffer(0.1 / photo.g).covers(shapely.LineString(arc)):
                continue
            key = a["id"] + "-" + str(ia) + "-" + b["id"] + "-" + str(ib)
            stub = dict(
                id="valley-link-" + key,
                points=arc.tolist(),
                score=min(a.get("score", 0), b.get("score", 0)),
                kind="valley",
                source="candidateValleyBridge",
                tips=[[a["id"], int(ia)], [b["id"], int(ib)]],
            )
            coords, kind = variants(photo, arc)
            groups.append(
                line_group(
                    photo, layer, stub, coords, ["bridge"] + ["bridge_fit"] * (len(kind) - 1)
                )
            )
    return groups


def apex_group(photo, layers):
    layer, g = layers["automatic"], photo.g
    records = []

    def put(p, k, score=0):
        records.append((p, k, score))

    for name in ("automatic", "review"):
        for r in layers[name]["apexes"]:
            put(r["point"], name, r.get("score", 0))
    for r in photo.peaks:
        put(r["point"], "image_peak", r["score"])
    u, all_tips = [], []
    for r in layer["lines"]:
        if r["kind"] not in ("ridge", "hip"):
            continue
        pts = np.asarray(r["points"])
        direction, _, _ = vectors(pts)
        for j, pt in enumerate(pts):
            put(pt, r["kind"] + "_tip", r.get("score", 0))
            all_tips.append(pt)
            u.append(direction * (1 - 2 * j))
    nodes = np.array(all_tips).reshape(-1, 2)
    for pt in nodes:
        cluster = nodes[np.linalg.norm(nodes - pt, axis=1) * g < 0.65]
        if len(cluster) > 1:
            put(cluster.mean(0), "junction")
    if not records:
        return Group(None, np.empty((0, 2)), [], np.empty((0, len(APEX_FEATURES)), np.float32))
    # Repeated graph coordinates must vote together, without duplicating training points.
    unique = {}
    for pt, k, score in records:
        key = tuple(np.round(pt, 4))
        kinds, old = unique.get(key, (set(), 0))
        kinds.add(k)
        unique[key] = kinds, max(old, score)
    p = np.asarray(list(unique))
    kinds = [e[0] for e in unique.values()]
    v = photo.field(photo.crests[16], p)
    offsets = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]]) * 0.30 / g
    near = photo.field(photo.crests[16], p[:, None] + offsets).max(1)
    ends = [tips(layer, k) for k in ("ridge", "hip", "valley")]

    def counts(nodes, r):
        return (np.linalg.norm(p[:, None] - nodes, axis=2) * g <= r).sum(1)

    diversity = np.zeros(len(p))
    for i, pt in enumerate(p):
        directions = (
            np.asarray(u)[np.linalg.norm(nodes - pt, axis=1) * g <= 0.8] if len(nodes) else []
        )
        if len(directions) > 1:
            dots = np.clip(abs(directions @ directions.T), 0, 1)
            diversity[i] = 1 - dots.min()
    feats = [
        v,
        near,
        np.maximum(photo.field(photo.crests[0], p), photo.field(photo.crests[8], p)),
        shapely.distance(shapely.points(p), photo.roof.boundary) * g,
        closest(p, [r["point"] for r in layer["apexes"]], g),
        [e[1] for e in unique.values()],
        *[closest(p, n, g) for n in ends],
        counts(ends[0], 0.3),
        counts(ends[1], 0.3),
        *[counts(n, 0.8) for n in ends],
        diversity,
        closest(p, [r["point"] for r in photo.peaks], g),
        *[[kind in s for s in kinds] for kind in APEX_TYPES],
    ]
    return Group(None, p, kinds, np.stack(feats, axis=1).astype(np.float32))


RELATIVE_FEATURES = (*VALLEY_FEATURES, *("delta_" + name for name in VALLEY_FEATURES))


def relative_features(x, original):
    return np.c_[x, x - original]
