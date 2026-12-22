"""Correct either end of a proposed roof valley with learned offsets and native image seams."""

import cv2
import numpy as np
from shapely import contains_xy
from shapely.geometry import LineString

from . import roof_wing_axes as wings
from . import valley_endpoint_field as field


def seed_frame(seed):
    d = seed[1] - seed[0]
    length = max(0.01, np.linalg.norm(d))
    u = d / length
    return np.stack([u, [-u[1], u[0]]]), length


def offsets(seed, target):
    basis, lens = seed_frame(seed)
    return (target - seed) @ basis.T / lens


class Routes:
    def __init__(self, image, roof, g):
        self.bank = field.Endpoints(image, roof, g)
        self.roof = roof
        self.g = g
        self.orig = np.floor(roof.bounds[:2]).astype(int) - 4
        end = np.ceil(roof.bounds[2:]).astype(int) + 5
        gray = np.asarray(image.crop((*self.orig, *end)).convert("L"))
        scale = np.clip(g / 0.14, 0.70, 2.5)
        work = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
        )
        raw = (
            cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(work)[0]
            if min(work.shape) > 9
            else None
        )
        lines = np.asarray(raw if raw is not None else []).reshape(-1, 2, 2)
        lines = ((lines + 0.5) / scale - 0.5 + self.orig) * g
        length = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
        center = lines.mean(1) / g
        take = (length >= 1.0) & contains_xy(roof, center[:, 0], center[:, 1])
        self.native = lines[take][np.argsort(-length[take], kind="stable")[:110]]
        delta = self.native[:, 1] - self.native[:, 0]
        self.length = np.linalg.norm(delta, axis=1)
        self.dirs = delta / np.maximum(self.length[:, None], 0.01)
        self.outer = roof.buffer(0.17 / g)

    def seeds(self, base):
        seeds = [
            np.asarray(r["points"]) * self.g
            for r in [*base["lines"], *base["wingReview"]]
            if r["kind"] == "valley"
        ]
        if self.bank.anchors:
            if self.bank.photo is None:
                self.bank.photo = wings.Photo(self.bank.image, self.roof, self.g)
            from shapely.affinity import scale

            metric = scale(self.roof, xfact=self.g, yfact=self.g, origin=(0, 0))
            axes = wings.axes_for(metric, self.bank.photo)
            seeds.extend(p for p, _ in wings.wing_geometry(metric, axes)["valley"])
        unique = {}
        for seed in seeds:
            if np.linalg.norm(seed[1] - seed[0]) < 1.2:
                continue
            key = tuple(sorted(map(tuple, np.rint(seed / 0.70).astype(int))))
            unique.setdefault(key, seed)
        all_seeds = list(unique.values())
        if len(all_seeds) <= 26:
            return all_seeds
        # Give each outlet a turn before considering additional rays from the same corner.
        groups = {}
        for p in all_seeds:
            groups.setdefault(tuple(np.rint(p[0] / 0.65).astype(int)), []).append(p)
        return [
            group[j]
            for j in range(max(map(len, groups.values())))
            for group in groups.values()
            if j < len(group)
        ][:26]

    def alternatives(self, seed, code):
        basis, length = seed_frame(seed)
        # The codebook moves both ends in the seed's local frame, without assuming the outlet is fixed.
        blocks = [seed[None] + (code @ basis) * length, seed[None]]
        for factor in (0.55, 0.74, 0.90, 1.15):
            for angle in (-24, -12, 0, 12, 24):
                a = np.radians(angle)
                tip = seed[0] + factor * length * (np.cos(a) * basis[0] + np.sin(a) * basis[1])
                blocks.append(np.array([[seed[0], tip]]))
        if len(self.native):
            delta = seed[0] - self.native[:, 0]
            t = (delta * self.dirs).sum(1)
            perp = abs(field.cross(delta, self.dirs))
            cos = self.dirs @ basis[0]
            near = np.maximum(0, np.maximum(-t, t - self.length))
            select = np.flatnonzero((perp <= 0.9) & (near <= 2.0) & (abs(cos) > 0.47))
            select = select[np.argsort((perp + 0.35 * near)[select], kind="stable")[:9]]
            for i in select:
                u = self.dirs[i] * np.sign(cos[i])
                p = seed[0] - delta[i] + t[i] * self.dirs[i]
                projected = (self.native[i] - p) @ u
                far = projected.max()
                if far < 0.75:
                    continue
                for distance in (far, min(1.5, abs(projected.min())) + far, length, 0.78 * length):
                    if distance >= 1.25:
                        blocks.append(np.array([[p, p + u * distance]]))
                # A true junction can terminate at the end of a second visible seam.
                relative = self.native.reshape(-1, 2) - p
                along = relative @ u
                across = abs(field.cross(relative, u))
                good = (
                    (across < 0.35)
                    & (along > 1.25)
                    & (along < 1.8 * length + 1)
                    & (along < far + 1.8)
                )
                for tail in along[good][:10]:
                    blocks.append(np.array([[p, p + u * tail]]))
        lines = np.concatenate(blocks)
        sizes = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
        ok = (sizes >= 1.2) & (sizes <= 23)
        for frac in (0.05, 0.4, 0.75, 0.96):
            station = (lines[:, 0] * (1 - frac) + lines[:, 1] * frac) / self.g
            ok &= contains_xy(self.outer, station[:, 0], station[:, 1])
        clean = lines[ok]
        _, ix = np.unique(
            np.round(clean.reshape(-1, 4) / 0.10).astype(int), axis=0, return_index=True
        )
        return clean[np.sort(ix)]

    def descriptors(self, seed, lines):
        if not len(lines):
            return np.empty((0, 0))
        bank = self.bank
        u, lens = seed_frame(seed)
        if bank.anchors:
            anchor = min(bank.anchors, key=lambda a: np.linalg.norm(seed - a.start, axis=1).min())
        else:
            span = max(2, np.sqrt(self.roof.area) * self.g)
            anchor = field.Anchor(
                seed[0],
                u[0],
                np.stack([u[1], u[0]]),
                np.array([span, span]),
                np.array([span, span]),
            )
        x = bank.features(anchor, lines)
        residual = (lines - seed) @ u.T / lens
        delta = lines[:, 1] - lines[:, 0]
        length = np.linalg.norm(delta, axis=1)
        rays = delta / np.maximum(length[:, None], 0.01)
        # Treat left and right symmetrically. Compare where the line actually ends against photographic line ends.
        extra = [
            np.full(len(x), lens),
            length / lens,
            rays @ u[0],
            *abs(residual[:, :, 1]).T,
            *residual[:, :, 0].T,
        ]
        if len(self.native):
            direct = abs(rays @ self.dirs.T)
            mid = lines.mean(1)
            diff = mid[:, None] - self.native[None, :, 0]
            side = abs(field.cross(diff, self.dirs))
            pos = (diff * self.dirs).sum(-1)
            ahead = abs(np.sum(rays[:, None] * self.dirs, axis=-1)) * length[:, None] / 2
            cover = np.maximum(
                0, np.minimum(pos + ahead, self.length) - np.maximum(pos - ahead, 0)
            ) / np.maximum(length[:, None], 0.1)
            support = cover * np.exp(-(side**2) / 0.3) * np.clip((direct - 0.88) / 0.12, 0, 1) ** 2
            extra.append(support.max(1))
            ends = self.native.reshape(-1, 2)
            for j in (0, 1):
                extra.append(
                    np.minimum(12, np.linalg.norm(lines[:, j, None] - ends, axis=-1).min(1))
                )
        else:
            extra.extend([np.zeros(len(x)), np.full(len(x), 12), np.full(len(x), 12)])
        return np.column_stack([x, *extra]).astype(np.float32)

    def bank_for_seed(self, seed, code):
        lines = []
        xs = []
        for orient in (seed, seed[::-1]):
            routes = self.alternatives(orient, code)
            if len(routes):
                lines.append(routes)
                xs.append(self.descriptors(orient, routes))
        if not lines:
            return np.empty((0, 2, 2)), np.empty((0, 0))
        return np.concatenate(lines), np.vstack(xs)

    def ranks(self, base, code, weights):
        raw = []
        xs = []
        lengths = []
        for seed in self.seeds(base):
            p, x = self.bank_for_seed(seed, code)
            if len(x):
                raw.append(p)
                xs.append(x)
                lengths.append(len(x))
        if not xs:
            return []
        scores = field.probabilities(np.vstack(xs), weights)
        i = 0
        out = []
        for seed_id, (p, x, n) in enumerate(zip(raw, xs, lengths, strict=True)):
            s = scores[i : i + n]
            i += n
            j = int(np.argmax(s))
            line = p[j] / self.g
            if not self.outer.covers(LineString(line)):
                continue
            # field.apply uses the first end to compare outlets. Use the nearest returning eave when known.
            if self.bank.anchors:
                d = np.linalg.norm(
                    p[j][:, None] - np.array([a.start for a in self.bank.anchors]), axis=-1
                ).min(1)
                if d[1] < d[0]:
                    line = line[::-1]
            out.append(
                dict(
                    anchor=1000 + seed_id,
                    score=float(s[j]),
                    points=line.tolist(),
                    routeFeatures=x[j].tolist(),
                )
            )
        return out
