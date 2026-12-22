"""Resolve two transverse fold traces by learning the support of each arm on the native aerial."""

from itertools import product

import cv2
import numpy as np

from . import roof_fold_junctions as geometry
from . import vicmap_fold_vectors as vectors
from . import vicmap_junction_folds as graph
from .training.train_vicmap_long_folds import endpoint_score

KINDS = vectors.KINDS
LAYOUTS = np.asarray([m for m in product((0, 1), repeat=4) if 2 <= sum(m) <= 3], dtype=bool)


def crossing(a, b, g):
    a, b = np.asarray(a), np.asarray(b)
    pos = geometry.intersect(a, b)
    if pos is None:
        return None
    for edge in (a, b):
        v = edge[1] - edge[0]
        n = np.linalg.norm(v)
        if n == 0:
            return None
        along = (pos - edge[0]) @ v / n
        if min(along, n - along) * g < 0.36:
            return None
    return pos


def sample(layer, points):
    shape = points.shape[:-1]
    xy = points.reshape(-1, points.shape[-2], 2).astype("float32")
    # OpenCV limits the height of a single remap to a signed 16-bit dimension.
    vals = [
        cv2.remap(
            layer,
            chunk[:, :, 0],
            chunk[:, :, 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        for chunk in np.array_split(xy, max(1, (len(xy) + 4095) // 4096))
    ]
    return np.concatenate(vals).reshape(*shape, *layer.shape[2:])


class Photo:
    def __init__(self, image, roof, g):
        self.g = g
        self.roof = roof
        rgb = np.asarray(image.convert("RGB"))
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype("float32") / 255
        mask = np.zeros(rgb.shape[:2], "uint8")
        for ring, ink in [(roof.exterior, 1), *((r, 0) for r in roof.interiors)]:
            cv2.fillPoly(mask, [np.rint(ring.coords).astype("int32")], ink)
        valid = mask.astype(bool)
        norm = max(0.060, np.std(lab[:, :, 0][valid]) if valid.any() else 0.12)
        self.gray = lab[:, :, 0].copy() / norm
        self.color = lab[:, :, 1:].copy() * 8
        small = cv2.GaussianBlur(self.gray, (0, 0), max(0.65, 0.12 / g))
        wide = cv2.GaussianBlur(self.gray, (0, 0), max(1.0, 0.48 / g))
        self.texture = cv2.GaussianBlur(np.abs(self.gray - small), (0, 0), max(1.0, 0.25 / g))
        self.bands = np.stack((small, wide, self.texture), axis=-1)
        self.eave = (
            cv2.distanceTransform(mask, cv2.DIST_L2, 5)
            - cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
        ) * g

    def strips(self, segments):
        seg = np.asarray(segments)
        v = seg[:, 1] - seg[:, 0]
        n = np.linalg.norm(v, axis=1)
        u = v / np.maximum(n[:, None], 1.0e-8)
        normal = u[:, ::-1] * [-1, 1]
        at = np.linspace(0.08, 0.94, 17)[None, :, None]
        xy = seg[:, :1] + v[:, None] * at
        # A slight uniform offset absorbs subpixel placement. It cannot switch between parallel edges.
        offsets = np.array([-1.15, -0.68, -0.38, -0.19, 0, 0.19, 0.38, 0.68, 1.15])
        grid = xy[:, :, None, :] + offsets[None, None, :, None] * normal[:, None, None, :] / self.g
        bands = sample(self.bands, grid)
        y = bands[:, :, :, 0]
        colour = sample(self.color, grid[:, :, ::2, :])
        ds = sample(self.eave, xy)
        near = np.sort(sample(self.eave, seg), axis=1)
        cols = [
            np.log1p(n * self.g),
            near[:, 0],
            near[:, 1],
            np.min(ds, axis=1),
            (ds > 0).mean(1),
            np.mean(bands[:, :, :, 2], axis=(1, 2)),
        ]
        for left, right in ((3, 5), (2, 6), (1, 7), (0, 8)):
            delta = y[:, :, left] - y[:, :, right]
            cap = y[:, :, 4] - (y[:, :, left] + y[:, :, right]) * 0.5
            for d in (delta, cap):
                absolute = np.abs(d)
                cols.extend(
                    (
                        abs(d.mean(1)),
                        absolute.mean(1),
                        np.quantile(absolute, 0.2, axis=1),
                        abs(np.sign(d).mean(1)),
                        np.min([abs(a.mean(1)) for a in np.array_split(d, 3, axis=1)], axis=0),
                    )
                )
        dx = np.abs(np.diff(y, axis=2))
        central = dx[:, :, 2:6].max(2)
        flank = np.maximum(dx[:, :, 0], dx[:, :, -1])
        chroma = np.linalg.norm(colour[:, :, 1] - colour[:, :, 3], axis=-1)
        contrast = np.abs(bands[:, :, 2, 1] - bands[:, :, 6, 1])
        cols.extend(
            (
                central.mean(1),
                (central - flank).mean(1),
                (central > flank).mean(1),
                chroma.mean(1),
                np.quantile(chroma, 0.2, axis=1),
                contrast.mean(1),
            )
        )
        return np.stack(cols, axis=1).astype("float32")

    def describe(self, pairs, points, kinds):
        if not len(pairs):
            return np.empty((0, 4, 0), dtype="float32")
        ps = np.asarray(pairs)
        z = np.asarray(points)
        ends = ps.reshape(-1, 4, 2)
        rays = np.stack((np.broadcast_to(z[:, None], ends.shape), ends), axis=-2)
        raw = self.strips(rays.reshape(-1, 2, 2)).reshape(len(ps), 4, -1)
        vec = ps[:, :, 1] - ps[:, :, 0]
        unit = vec / np.maximum(np.linalg.norm(vec, axis=2, keepdims=True), 1.0e-8)
        angle = abs(np.sum(unit[:, 0] * unit[:, 1], axis=1))
        out = []
        k = np.eye(len(KINDS), dtype="float32")[np.asarray(kinds)]
        for i in range(4):
            j = i // 2
            other = raw[:, 2 * (1 - j) : 2 * (1 - j) + 2]
            out.append(
                np.column_stack(
                    (
                        raw[:, i],
                        raw[:, i ^ 1],
                        raw[:, i] - raw[:, i ^ 1],
                        other.mean(1),
                        np.abs(other[:, 0] - other[:, 1]),
                        k[:, j],
                        k[:, 1 - j],
                        angle,
                    )
                )
            )
        return np.stack(out, axis=1).astype("float32")


def probabilities(x, weights):
    if not len(x):
        return np.empty((0, 4))
    logits = endpoint_score(weights, x.reshape(-1, x.shape[-1])).reshape(-1, 4)
    return 1 / (1 + np.exp(-np.clip(logits, -35, 35)))


def hypotheses(raw, base, g):
    """Find independent optical traces crossing a single inherited line within the roof."""
    pairs = []
    originals = [np.asarray(line["points"]) for line in base]
    for a in raw:
        p = np.asarray(a["points"])
        clashes = [i for i, e in enumerate(originals) if graph.conflicts(p, e, g)]
        if len(clashes) != 1:
            continue
        j = clashes[0]
        b = base[j]
        pt = crossing(p, originals[j], g)
        if pt is None:
            continue
        pairs.append(
            dict(
                proposal=a,
                base=j,
                paths=np.array([p, originals[j]]),
                point=pt,
                kinds=[KINDS.index(a["kind"]), KINDS.index(b["kind"])],
            )
        )
    return pairs


def layout(pair, prob, g, policy):
    """Compare a continuous fold, a T, or two ends meeting. Never create two crossing interiors."""
    a, b = pair["paths"]
    node = pair["point"]
    lengths = np.linalg.norm(np.concatenate((a, b)) - node, axis=1) * g
    odds = np.log(np.clip(prob, 0.002, 0.998) / np.clip(1 - prob, 0.002, 0.998))
    strict = pair["proposal"]["level"] == "strict"
    # Optical detection and the ray head are separate signals. Limit the influence of the
    # former to the proposed line, and use a lower bound on ray lengths to avoid slivers.
    odds[:2] += policy["optical"] if strict else 0.15 * policy["optical"]
    scores = LAYOUTS @ odds
    scores -= policy["complexity"] * (LAYOUTS.sum(1) - 2)
    allowed = ~np.any(LAYOUTS & (lengths < 0.50)[None], axis=1)
    geometry_first = strict and policy["resolve"]
    if geometry_first:
        allowed &= LAYOUTS[:, :2].any(1)
    if policy.get("join") and strict and min(max(prob[:2]), max(prob[2:])) >= 0.20:
        # Both axes have at least one supported arm. Compare all four T orientations.
        allowed &= LAYOUTS.sum(1) == 3
    scores[~allowed] = -np.inf
    if not np.isfinite(scores).any():
        return None
    i = int(np.argmax(scores))
    mask = LAYOUTS[i]
    if not mask[:2].any():
        return None
    # Above the cap, a meeting may be a true layered crossing. Leave it in the ordinary review queue.
    if np.min(prob) > 0.93:
        return None
    advantage = scores[i] - odds[2:].sum()
    if not geometry_first and advantage < policy["margin"]:
        return None
    return mask, float(advantage)


def segment(path, node, keep):
    if keep.all():
        return np.asarray(path)
    if not keep.any():
        return None
    return np.stack((path[0], node)) if keep[0] else np.stack((node, path[1]))


def apply(base, pairs, ps, g, policy):
    changes = []
    for i, (pair, prob) in enumerate(zip(pairs, ps, strict=True)):
        if pair["proposal"]["level"] != "strict" and not policy["wider"]:
            continue
        choice = layout(pair, prob, g, policy)
        if choice is not None:
            mask, gain = choice
            changes.append(
                (pair["proposal"]["level"] == "strict", gain, pair["proposal"]["score"], i, mask)
            )
    changes.sort(key=lambda v: v[:3], reverse=True)
    kept = dict(enumerate(base))
    inserted = []
    edits = []
    for _, gain, _, i, mask in changes:
        if len(edits) >= policy["limit"]:
            break
        pair = pairs[i]
        j = pair["base"]
        if j not in kept:
            continue
        lines = []
        node = np.round(pair["point"], 5)
        for raw, path, ends in zip(
            (pair["proposal"], base[j]), pair["paths"], mask.reshape(2, 2), strict=True
        ):
            edge = segment(path, node, ends)
            if edge is not None:
                lines.append(
                    dict(
                        kind=raw["kind"],
                        points=np.round(edge, 5).tolist(),
                        source="native junction termination",
                    )
                )
        remaining = [np.asarray(z["points"]) for k, z in kept.items() if k != j] + [
            np.asarray(z["points"]) for z in inserted
        ]
        # Clipping the inherited line cannot introduce a new crossing with an untouched line.
        if any(graph.conflicts(np.asarray(lines[0]["points"]), p, g) for p in remaining):
            continue
        del kept[j]
        inserted.extend(lines)
        edits.append(
            dict(
                proposal=pair["proposal"],
                inherited=base[j],
                junction=node.tolist(),
                arms=mask.tolist(),
                support=np.round(ps[i], 5).tolist(),
                gain=round(gain, 5),
                drawn=lines,
            )
        )
    return list(kept.values()) + inserted, edits
