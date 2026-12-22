"""Sample independent, photograph-registered surface heights across local roof steps."""

import cv2
import numpy as np
from PIL import Image
from shapely.geometry.polygon import orient

from . import roof_local_terraces as optical
from .roof_terrace_evidence import RoofImage


class Relief:
    def __init__(self, surface, roof, g):
        grid, origin, self.cell, self.spec = surface
        self.scale = g / self.cell
        corners = (np.asarray(roof.bounds).reshape(2, 2) - origin) * self.scale
        pad = int(np.ceil(5 / self.cell))
        lo = np.maximum(0, np.floor(corners[0]).astype(int) - pad)
        hi = np.minimum(grid.shape[::-1], np.ceil(corners[1]).astype(int) + pad + 1)
        self.grid = np.asarray(grid[lo[1] : hi[1], lo[0] : hi[0]], dtype=np.float32)
        invalid = (self.grid <= -1000) | (self.grid >= 10000)
        if invalid.any():
            self.grid = np.where(invalid, np.nan, self.grid)
        self.origin = np.asarray(origin) + lo / self.scale
        self.shift = np.zeros(2)
        self.g = g
        ring = np.array(orient(roof, sign=1).exterior.coords)
        d = np.diff(ring, axis=0)
        length = np.linalg.norm(d, axis=1) * g
        sites, normals = [], []
        for a, v, size in zip(ring[:-1], d, length, strict=True):
            if size < 1:
                continue
            t = np.linspace(0.12, 0.88, max(2, min(40, int(size))))
            sites.extend(a + t[:, None] * v)
            normals.extend([v[::-1] * [-1, 1] / np.linalg.norm(v)] * len(t))
        if len(sites) < 4:
            return
        # Register the exterior wall's measured height drop before reading internal boundaries.
        # Capped voting prevents one neighbouring tree or tall facade from shifting the footprint.
        centre, normal = np.array(sites), np.array(normals)
        shifts = np.array(
            [(x, y) for x in np.arange(-1.0, 1.001, 0.25) for y in np.arange(-1.0, 1.001, 0.25)]
        )
        q = centre[:, None, :] + np.array([-0.55, 0.55])[None, :, None] * normal[:, None] / g
        obs = self.sample(q[None] + shifts[:, None, None] / g)
        vote = np.nan_to_num(np.clip((obs[:, :, 1] - obs[:, :, 0]) / 2.5, 0, 1)).mean(axis=1)
        best = np.argmax(vote - 0.027 * np.linalg.norm(shifts, axis=1))
        if vote[best] > 0.22:
            self.shift = shifts[best] / g

    def sample(self, xy):
        coords = ((xy + self.shift - self.origin) * self.scale).astype(np.float32)
        flat = coords.reshape(-1, 2)
        out = np.empty(len(flat), np.float32)
        for lo in range(0, len(flat), 16000):
            block = flat[lo : lo + 16000]
            out[lo : lo + len(block)] = cv2.remap(
                self.grid,
                block[:, None],
                None,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=float("nan"),
            )[:, 0]
        return out.reshape(xy.shape[:-1])

    def features(self, p):
        d = p[:, 1] - p[:, 0]
        norm = np.linalg.norm(d, axis=1)
        normal = d[:, ::-1] * [-1, 1] / norm[:, None]
        centres = p[:, :1] + np.linspace(0.12, 0.88, 13)[None, :, None] * d[:, None]
        offsets = np.array([-1.5, -1, -0.6, -0.3, 0, 0.3, 0.6, 1, 1.5])
        z = self.sample(
            centres[:, :, None] + offsets[None, None, :, None] * normal[:, None, None] / self.g
        )
        valid = np.isfinite(z).all(axis=2)
        safe = np.where(valid[:, :, None], z, 0)
        a, b = (safe[:, :, 2] - safe[:, :, 0]) / 0.9, (safe[:, :, 8] - safe[:, :, 6]) / 0.9
        jump = (safe[:, :, 6] - 0.6 * b) - (safe[:, :, 2] + 0.6 * a)
        centre_jump = safe[:, :, 5] - safe[:, :, 3] - 0.3 * (a + b)
        flank = np.minimum(abs(a), abs(b))
        # A level plane has low grade both across the wall and along its length.
        along = np.diff(safe[:, :, [1, 7]], axis=1) / np.maximum(
            (norm * self.g * 0.76 / 12)[:, None, None], 0.15
        )
        along_grade = np.median(abs(along), axis=1)
        side_grade = np.hypot(np.median(abs(np.stack((a, b), axis=2)), axis=1), along_grade)
        majority = abs(np.sign(jump).mean(axis=1))
        edge = np.abs(np.diff(safe, axis=2) / np.diff(offsets))
        x = [
            valid.mean(axis=1),
            abs(np.median(jump, axis=1)),
            abs(np.median(centre_jump, axis=1)),
            majority,
            side_grade.min(axis=1),
            side_grade.max(axis=1),
            np.median(np.abs(jump - np.median(jump, axis=1)[:, None]), axis=1),
        ]
        for v in (
            abs(jump),
            abs(centre_jump),
            flank,
            edge[:, :, 2:6].max(axis=2),
            edge[:, :, [0, 7]].max(axis=2),
        ):
            x.extend(
                [np.quantile(v, 0.2, axis=1), np.median(v, axis=1), np.quantile(v, 0.80, axis=1)]
            )
        for threshold in (0.35, 0.65, 1.2):
            x.extend(
                [
                    (jump > threshold).mean(axis=1).clip(0, 1) + (jump < -threshold).mean(axis=1),
                    np.maximum((jump > threshold).mean(axis=1), (jump < -threshold).mean(axis=1)),
                ]
            )
        return np.column_stack(x).astype(np.float32)

    def height_view(self, r):
        y, x = np.indices(r.gray.shape, dtype=float)
        xy = np.stack((x, y), axis=-1) / r.scale + r.origin
        z = self.sample(xy)
        interior = z[(r.distance > 0.4) & np.isfinite(z)]
        if len(interior) < 45:
            return None
        lo, hi = np.percentile(interior, [4, 96])
        if hi - lo < 0.25:
            return None
        tone = (np.nan_to_num(z, nan=lo) - (hi + lo) / 2) / max(2.0, hi - lo)
        im = Image.fromarray(np.uint8(np.clip(128 + 200 * tone, 0, 255))).convert("RGB")
        view = RoofImage(im, r.roof, r.g)
        view.origin = r.origin + view.origin / r.scale
        view.scale *= r.scale
        return view


def observations(readers, roof, g, surface, rgb=None):
    p, s, x = rgb if rgb is not None else optical.observations(readers, roof, g)
    relief = Relief(surface, roof, g)
    height_view = relief.height_view(readers[0])
    if height_view is not None:
        q, _ = optical.proposal_set([height_view], roof, g)
        original = {
            tuple(sorted(tuple(v) for v in np.rint(path * g / 0.20).astype(int))) for path in p
        }
        extra = []
        for path in q:
            key = tuple(sorted(tuple(v) for v in np.rint(path * g / 0.20).astype(int)))
            if key not in original:
                extra.append(path)
                original.add(key)
        if extra:
            extra = np.asarray(extra)
            source = np.full(len(extra), 3, dtype=np.int8)
            views = np.stack([optical.view_features(r, extra, source) for r in readers])
            additional = np.column_stack(
                [
                    views.mean(axis=0),
                    np.ptp(views, axis=0)[:, 12:],
                    np.full(len(extra), len(readers) > 1),
                ]
            )
            p, s = np.concatenate((p, extra)), np.r_[s, source]
            x = np.vstack((x, additional)) if x is not None and len(x) else additional
    if not len(p):
        return p, s, None
    return p, s, np.column_stack([relief.features(p), x[:, :45]]).astype(np.float32)


def usable(surface, roof, g):
    if surface is None:
        return False
    grid, origin, cell, spec = surface
    if not spec.get("heightSha256") or not spec.get("source") or not 0.12 <= cell <= 1.05:
        return False
    lo, hi = (np.asarray(roof.bounds).reshape(2, 2) - origin) * g / cell
    if np.any(lo < -0.5) or np.any(hi > np.array(grid.shape[::-1]) - 0.5):
        return False
    crop = grid[max(0, int(lo[1])) : int(hi[1]) + 1, max(0, int(lo[0])) : int(hi[0]) + 1]
    return bool(crop.size and (np.isfinite(crop) & (crop > -1000) & (crop < 10000)).mean() >= 0.80)


def scores(x, weights):
    flat = optical.predict_head(x, weights, "laserflat")
    step = optical.predict_head(x, weights, "laserstep")
    return np.where(x[:, 0] >= 0.80, step * np.sqrt(flat), 0), flat
