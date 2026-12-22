"""Propose full roof spans between eaves and observed junctions, then decode one typed graph."""

import cv2
import numpy as np
from shapely import covers, linestrings
from shapely.geometry import Polygon

from . import valley_branches as branches
from . import vicmap_junction_folds as junction
from . import vicmap_long_folds as previous
from . import vicmap_optical_repairs as strips

KINDS = previous.KINDS
EMPTY = np.empty((0, 2, 2), float)


def spaced(points, minimum, limit):
    out = []
    for q in points:
        if not out or np.square(np.asarray(out) - q).sum(1).min() >= minimum**2:
            out.append(q)
        if len(out) >= limit:
            break
    return np.asarray(out, float).reshape(-1, 2)


def sample(array, xy):
    shape = xy.shape[:-1]
    loc = xy.reshape(len(xy), -1, 2).astype("float32")
    return cv2.remap(
        array, loc[:, :, 0], loc[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).reshape(shape)


class Creases:
    def __init__(self, photo, roof, g, frame, pred, prior, attachments):
        self.frame, self.field, self.g = frame, pred, g
        self.roof = roof
        self.origin = frame["origin"]
        self.scale = frame["scale"]
        self.cell = g / self.scale
        self.mask = frame["mask"]
        simple, reflex, _, convex = branches._outline(roof, g)
        self.reflex, self.convex = reflex, convex
        ring = np.asarray(simple.exterior.coords)
        eaves = np.diff(ring, axis=0)
        eaveLength = np.linalg.norm(eaves, axis=1)
        self.axis = eaves[eaveLength.argmax()] / max(eaveLength.max(), 1e-8)
        origin = np.maximum(0, np.floor(roof.bounds[:2]).astype(int) - 4)
        top = np.minimum(photo.size, np.ceil(roof.bounds[2:]).astype(int) + 5)
        gray = np.asarray(photo.crop((*origin, *top)).convert("L"))
        raw = branches._optical(gray, origin, roof, g)
        skel = branches._skeleton(simple, origin, g)
        self.skel = skel
        self.native = raw
        original = np.array([[m["points"][0], m["points"][-1]] for m in prior], float).reshape(
            -1, 2, 2
        )
        maps = pred[:3].max(0)
        learned = self.heat_runs(pred)
        endpoints = pred[3]
        near = max(3, 2 * int(round(0.45 / self.cell)) + 1)
        peaks = np.argwhere(
            (cv2.dilate(endpoints, np.ones((near, near), "uint8")) == endpoints) & (self.mask > 0)
        )
        peaks = peaks[np.argsort(-endpoints[tuple(peaks.T)], kind="stable")[:45]][:, ::-1]
        gft = cv2.goodFeaturesToTrack(gray, 55, 0.035, max(3, 0.72 / g))
        native_vertices = (gft.reshape(-1, 2) + origin) if gft is not None else np.empty((0, 2))
        # Use intersections of differently oriented runs. Two panel rails cannot vote for a junction.
        interior = branches._junctions(np.concatenate((raw, learned)), g)
        mids = (ring[:-1] + ring[1:]) * 0.5
        anchors = spaced(
            np.vstack(
                (
                    convex,
                    reflex,
                    peaks / self.scale + self.origin,
                    skel.reshape(-1, 2),
                    original.reshape(-1, 2),
                    interior,
                    mids[eaveLength * g >= 3.2],
                    native_vertices,
                )
            ),
            0.32 / g,
            122,
        )
        self.nodes = anchors
        strip = strips.strip_candidates(photo, roof, g, attachments)
        sources = np.concatenate((original, learned, skel, raw, strip))
        i, j = np.triu_indices(len(anchors), 1)
        pairs = np.stack((anchors[i], anchors[j]), axis=1)
        ps = np.concatenate((sources, pairs))
        lengths = np.linalg.norm(ps[:, 1] - ps[:, 0], axis=1) * g
        ps = ps[(lengths >= 1.05) & (lengths <= 60)]
        allowed = roof.buffer(0.08 / g)
        for part in attachments:
            if part.get("ring"):
                pg = Polygon(part["ring"], part.get("holes", []))
                if pg.is_valid:
                    allowed = allowed.difference(pg.buffer(-0.08 / g))
        ps = ps[covers(allowed, linestrings(ps))]
        ps = previous.pack_paths(ps, g)
        if len(ps) > 4300:
            q = ps.mean(1)
            mid = sample(maps, ((q - self.origin) * self.scale)[:, None])[:, 0]
            # Keep the optical runs, then distribute the remainder between likely and diverse spans.
            keeps = min(800, len(sources), len(ps))
            ids = np.arange(keeps, len(ps))
            strong = ids[np.argsort(-mid[ids], kind="stable")[:2500]]
            other = np.setdiff1d(ids, strong)
            n = min(len(other), 4300 - keeps - len(strong))
            take = other[np.linspace(0, len(other) - 1, n, dtype=int)] if n else []
            ps = ps[np.r_[np.arange(keeps), strong, take].astype(int)]
        self.paths = ps

    def heat_runs(self, pred):
        y, x = np.mgrid[: pred.shape[1], : pred.shape[2]].astype("float32")
        theta = 0.5 * np.arctan2(pred[5], pred[4])
        nx = -np.sin(theta)
        ny = np.cos(theta)
        allpaths = []
        for band in pred[:3]:
            a = cv2.remap(band, x + nx * 1.3, y + ny * 1.3, cv2.INTER_LINEAR)
            b = cv2.remap(band, x - nx * 1.3, y - ny * 1.3, cv2.INTER_LINEAR)
            valid = self.mask.astype(bool)
            if not valid.any():
                continue
            cut = max(0.15, float(np.quantile(band[valid], 0.68)))
            mask = ((band >= cut) & (band >= 0.985 * np.maximum(a, b)) & valid).astype("uint8")
            line = cv2.HoughLinesP(
                mask,
                1,
                np.pi / 180,
                threshold=max(6, round(1.3 / self.cell)),
                minLineLength=max(6, round(1.5 / self.cell)),
                maxLineGap=max(2, round(0.9 / self.cell)),
            )
            if line is not None:
                allpaths.extend(line.reshape(-1, 2, 2) / self.scale + self.origin)
        return np.array(allpaths, float).reshape(-1, 2, 2)

    def describe(self, ps):
        response = []
        for i in range(0, len(ps), 192):
            response.append(self._features(ps[i : i + 192]))
        return np.concatenate(response) if response else np.empty((0, 0), "float32")

    def _features(self, ps):
        v = ps[:, 1] - ps[:, 0]
        size = np.maximum(1e-7, np.linalg.norm(v, axis=1))
        u = v / size[:, None]
        n = u[:, ::-1] * [-1, 1]
        length = size * self.g
        at = np.linspace(0.025, 0.975, 19)[None, :, None]
        xy = ps[:, :1] + at * v[:, None]
        loc = (xy - self.origin) * self.scale
        ends = (ps - self.origin) * self.scale
        disp = n[:, None, :] / self.cell
        f = self.field
        im = self.frame["x"][0]
        angle = (
            sample(f[4], loc) * (u[:, 0] ** 2 - u[:, 1] ** 2)[:, None]
            + sample(f[5], loc) * (2 * u[:, 0] * u[:, 1])[:, None]
        )
        angle = 0.5 + 0.5 * angle
        cols = [
            np.log1p(length),
            np.minimum(length, 16) / 16,
            abs(u @ self.axis),
            np.max(np.abs(u @ np.stack((self.axis, self.axis[::-1] * [-1, 1])).T), axis=1),
        ]
        for band in f[:3]:
            mid = sample(band, loc)
            nearby = np.maximum(sample(band, loc + 0.19 * disp), sample(band, loc - 0.19 * disp))
            p = (0.72 * mid + 0.28 * nearby) * (0.42 + 0.58 * angle)
            thirds = np.sort(
                np.stack([z.mean(1) for z in np.array_split(p, 3, axis=1)], axis=1), axis=1
            )
            cols.extend(
                [
                    mid.mean(1),
                    p.mean(1),
                    np.quantile(p, 0.2, axis=1),
                    *thirds.T,
                    (mid > 0.35).mean(1),
                    (nearby - mid).mean(1),
                    (
                        0.5 * (sample(band, loc + 0.65 * disp) + sample(band, loc - 0.65 * disp))
                        - mid
                    ).mean(1),
                ]
            )
        cols.extend([angle.mean(1), np.quantile(angle, 0.2, axis=1)])
        for width in (0.30, 0.70, 1.2):
            mid = sample(im, loc)
            left = sample(im, loc + disp * width)
            right = sample(im, loc - disp * width)
            jump = left - right
            cap = mid - 0.5 * (left + right)
            cols.extend(
                [
                    abs(jump.mean(1)),
                    np.mean(abs(jump), 1),
                    abs(cap.mean(1)),
                    np.mean(abs(cap), 1),
                    np.quantile(abs(jump), 0.2, axis=1),
                ]
            )
        edt = sample(self.frame["x"][5], ends)
        cols.extend(np.sort(edt, axis=1).T)
        cols.extend(np.sort(sample(f[3], ends), axis=1).T)
        for nodes in (self.convex, self.reflex):
            ds = (
                np.linalg.norm(ps[:, :, None] - nodes, axis=3).min(2) * self.g
                if len(nodes)
                else np.full((len(ps), 2), 20.0)
            )
            cols.extend(np.log1p(np.minimum(20, np.sort(ds, axis=1))).T)
        # Check continuation beyond each end and alternative crease directions at the junction.
        ray = np.array([-1, 1])[None, :, None] * u[:, None] / self.cell
        wide = f[:3].max(0)
        ext = sample(wide, ends + ray * 0.75)
        cols.extend(np.sort(ext, axis=1).T)
        for width in (0.65, 1.3):
            theta = np.linspace(0, 2 * np.pi, 12, endpoint=False)
            fan = np.stack((np.cos(theta), np.sin(theta)), axis=1)
            ring = ends[:, :, None] + width / self.cell * fan
            ortho = (abs(u @ fan.T) < 0.8)[:, None, :]
            other = (sample(wide, ring) * ortho).max(2)
            cols.extend(np.sort(other, axis=1).T)
        # Fraction of each span independently covered by aligned optical or footprint lines.
        for pool in (self.native, self.skel):
            if not len(pool):
                cols.extend([np.zeros(len(ps))] * 2)
                continue
            vec = pool[:, 1] - pool[:, 0]
            vv = vec / np.maximum(np.linalg.norm(vec, axis=1)[:, None], 1e-7)
            aligned = np.clip((abs(u @ vv.T) - 0.95) / 0.05, 0, 1)
            gap = abs(np.einsum("nkd,nd->nk", pool.mean(1)[None] - ps.mean(1)[:, None], n)) * self.g
            proj = np.einsum("nkjd,nd->nkj", pool[None] - ps[:, None, :1], u)
            overlap = (
                np.maximum(0, np.minimum(proj.max(2), size[:, None]) - np.maximum(0, proj.min(2)))
                / size[:, None]
            )
            supported = aligned * np.exp(-0.5 * (gap / 0.38) ** 2) * overlap
            cols.extend([supported.max(1), np.minimum(supported.sum(1), 2)])
        return np.stack(cols, axis=1).astype("float32")


def decode(paths, probs, extent, g, policy):
    if not len(paths):
        return []
    types = probs[:, 1:]
    choice = types.argmax(1)
    merit = types[np.arange(len(paths)), choice] * (0.42 + 0.58 * np.clip(extent, 0, 1))
    length = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1) * g
    score = merit * (1 + policy["lengthBonus"] * np.minimum(length, 14) / 14)
    order = np.argsort(-score, kind="stable")
    keep = []
    for i in order:
        if score[i] < policy["threshold"]:
            break
        if len(keep) >= policy["limit"]:
            break
        if any(junction.conflicts(paths[i], paths[j], g) for j in keep):
            continue
        keep.append(i)
    return [
        dict(
            kind=KINDS[choice[i]],
            points=paths[i].round(5).tolist(),
            source="native learned fold field",
            score=round(float(merit[i]), 5),
        )
        for i in keep
    ]
