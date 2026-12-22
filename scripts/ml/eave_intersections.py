"""Extend visible eaves through a damaged chain. No address or label enters this module."""

from dataclasses import dataclass

import cv2
import numpy as np
from shapely import Polygon, box

from .level_contours import cross, raster
from .roof_corner_anchors import spans


@dataclass
class Patch:
    q: Polygon
    kind: str
    chain: np.ndarray
    replacement: np.ndarray
    run: tuple
    grow: object
    trim: object
    f: dict


def paths(p, g):
    """Project continuing runs. A short support next to an obstruction can have a noisy bearing."""
    v, t, _, d = spans(p)
    n = len(v)
    for i in range(n):
        if d[i] * g < 0.85:
            continue
        seq = np.roll(v, -i, axis=0)
        for links in range(1, min(9, n - 2)):
            k = (i + 1 + links) % n
            if d[k] * g < 0.85:
                continue
            a, b = seq[1], v[k]
            first, last = seq[0], seq[links + 2]
            u, w = t[i], t[k]
            s = cross(u, w)
            chain = seq[1 : links + 2]
            if np.linalg.norm(b - a) * g > 18:
                continue
            out = []
            if s > 0.86:
                x = cross(b - a, w) / s
                y = cross(u, b - a) / s
                if min(x, y) * g < 0.15 or max(x, y) * g > 12:
                    continue
                out.append(("rays", a + u * x))
                # Pin the reliable eave and the far end of the weaker eave. The short,
                # foliage-facing stub is no longer extrapolated independently.
                rot = np.array([-w[1], w[0]])
                bend = abs(u @ w)
                if bend > 0.001 and bend < 0.32:
                    j = u if d[i] >= d[k] else -rot
                    blended = u * d[i] ** 2 - rot * d[k] ** 2
                    for name, axis in [("square", j), ("joint", blended / np.linalg.norm(blended))]:
                        corner = first + axis * ((last - first) @ axis)
                        dist = max(abs(cross(corner - first, u)), abs(cross(corner - last, w)))
                        if dist * g < 1.65 and min((corner - a) @ u, (b - corner) @ w) * g > 0.12:
                            out.append((name, corner))
            elif links >= 2 and (u @ w) > 0.966 and 0.6 < g * ((b - a) @ u) < 12:
                if max(abs(cross(u, b - a)), abs(cross(w, b - a))) * g < 0.52:
                    out.append(("bridge", None))
            for name, c in out:
                if c is None:
                    rep = np.array([a, b])
                    ring = np.vstack((first, seq[1], seq[links + 1 :]))
                else:
                    rep = np.array([first, c, last])
                    ring = np.vstack((first, c, seq[links + 2 :]))
                q = Polygon(ring, p.interiors)
                if not q.is_valid or q.area <= p.area or q.area > 1.29 * p.area:
                    continue
                area = (q.area - p.area) * g * g
                if not 0.35 <= area <= 130:
                    continue
                grow = q - p
                trim = p - q
                if trim.area > 0.14 * grow.area:
                    continue
                segment = np.diff(chain, axis=0)
                length = np.linalg.norm(segment, axis=1)
                if min(length) < 1e-5:
                    continue
                dirs = segment / length[:, None]
                aligned = np.maximum(abs(dirs @ u), abs(dirs @ np.array([-u[1], u[0]])))
                at = np.vstack([u, dirs, w])
                turns = np.abs(np.sum(at[:-1] * at[1:], axis=1))
                crooked = (turns > 0.17) & (turns < 0.974)
                ext = grow.convex_hull
                tf = min(d[i], d[k]) / max(d[i], d[k])
                line = np.diff(rep, axis=0)
                line = line / np.maximum(1e-6, np.linalg.norm(line, axis=1))[:, None]
                # On a square candidate measure the residual at the original near ends.
                error = (
                    max(abs(cross(a - first, line[0])), abs(cross(b - last, line[-1]))) * g
                    if c is not None
                    else 0.0
                )
                features = dict(
                    links=links,
                    irregular=float(crooked.mean()),
                    sharp=float(min(aligned)),
                    axis=float(np.average(aligned, weights=length)),
                    right=float(abs(u @ w)),
                    shortM=float(min(d[i], d[k]) * g),
                    longM=float(max(d[i], d[k]) * g),
                    balance=float(tf),
                    newArea=area,
                    relative=grow.area / p.area,
                    removed=trim.area / grow.area,
                    solidity=grow.area / ext.area,
                    compact=grow.area / grow.length**2,
                    pathRatio=float(np.linalg.norm(b - a) / length.sum()),
                    fitError=error,
                    spanM=float(np.linalg.norm(a - b) * g),
                    balanceTurn=float(np.min(turns)),
                    isSquare=int(name == "square"),
                    isBlend=int(name == "joint"),
                    isBridge=int(c is None),
                )
                yield Patch(q, name, chain, rep, (i, k), grow, trim, features)


def profile(path, image, g):
    link = np.diff(path, axis=0)
    d = np.linalg.norm(link, axis=1)
    xy = path[:-1, None, :] + link[:, None, :] * np.linspace(0.05, 0.95, 19)[None, :, None]
    n = link[:, ::-1] * [1, -1] / d.clip(0.001)[:, None]
    points = (
        xy[:, :, None, :]
        + n[:, None, None, :] * np.array([-0.39, -0.14, 0.14, 0.39])[None, None, :, None] / g
    )
    data = cv2.remap(
        image,
        points.reshape(-1, 4, 2).astype("f"),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).reshape(len(link), 19, 4, -1)
    delta = np.linalg.norm((data[:, :, 1, :3] - data[:, :, 2, :3]) * [0.5, 1.0, 1.0], axis=-1)
    inner = data[:, :, 0, 3]
    outer = data[:, :, -1, 3]
    return [
        float(np.average(x.mean(1), weights=d))
        for x in [delta, inner, inner - outer, data[:, :, 0, 4], data[:, :, 3, 4]]
    ] + [float(delta.mean(1).min())]


class Scene:
    def __init__(self, sc, p):
        field, score = sc.field(p)
        self.score = score
        self.data = field
        self.im = np.dstack(
            [cv2.cvtColor(sc.im, cv2.COLOR_RGB2LAB).astype("f"), field[:, :, [0, 1]]]
        )
        self.frame = box(1, 1, sc.im.shape[1] - 2, sc.im.shape[0] - 2)

    def describe(self, p, patch, g):
        left, top, right, bottom = patch.grow.bounds
        pad = int(1.5 / g) + 1
        x, y = max(int(left) - pad, 0), max(int(top) - pad, 0)
        cut = np.s_[y : int(bottom) + pad, x : int(right) + pad]
        field = self.data[cut]
        im = self.im[cut]
        h, w = field.shape[:2]
        old = raster(p, x, y, w, h).astype(bool)
        area = raster(patch.q, x, y, w, h).astype(bool) & ~old
        rim = cv2.dilate(area.astype("uint8"), np.ones((pad, pad), "uint8")).astype(bool) & old
        if area.sum() < 5 or rim.sum() < 5:
            return False
        dark = im[:, :, 0] < 54
        veg = (field[:, :, 6] > 0.5) | (field[:, :, 3] > 0.27)
        visible = ~(veg | dark)
        ref = im[rim & visible, :3]
        diff = (
            np.linalg.norm((im[:, :, :3] - np.median(ref, axis=0)) * [0.32, 1.0, 1.0], axis=-1)
            if len(ref)
            else np.full(area.shape, 100.0)
        )
        same = (diff < 15) & visible
        f = patch.f
        f.update(
            match=self.score,
            tree=float(veg[area].mean()),
            shadow=float(dark[area].mean()),
            support=float(same[area].mean()),
            material=float(same[area].sum() / max(1, visible[area].sum())),
            roof=float(field[area, 0].mean()),
            rival=float(field[area, 1].mean()),
            cover=float(field[area, 2].mean()),
            background=float((visible & ~same & (field[:, :, 0] < 0.25))[area].mean()),
            localSupport=float(visible[rim].mean()),
        )
        for k, line in [("old", patch.chain), ("new", patch.replacement)]:
            for name, val in zip(
                ("contrast", "inside", "fall", "adjacent", "outside", "minEdge"),
                profile(line, self.im, g),
                strict=True,
            ):
                f[k + name] = val
        return True


def generate(p, sc, g):
    scene = None
    for a in paths(p, g):
        if scene is None:
            scene = Scene(sc, p)
        if not scene.frame.covers(a.grow):
            continue
        if scene.describe(p, a, g):
            yield a
