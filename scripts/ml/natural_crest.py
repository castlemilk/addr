"""Trace a single physical crest on an original aerial, between eaves or fold junctions."""

from enum import IntEnum

import cv2
import numpy as np
from shapely.geometry import LineString

from . import vicmap_ridge_continuation as base


class End(IntEnum):
    SEED = 0
    EAVE = 1
    FOLD = 2
    HIP = 3
    IMAGE = 4
    EARLIER = 5


def normal(u):
    return u[..., ::-1] * [-1, 1]


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def intervals(roof, center, u, reach):
    cut = roof.intersection(LineString([center - u * reach, center + u * reach]))
    out = []
    for part in getattr(cut, "geoms", [cut]):
        if part.geom_type == "LineString" and not part.is_empty:
            t = (np.asarray(part.coords) - center) @ u
            if t.max() - t.min() > 0.30:
                out.append((t.min(), t.max()))
    return out


def span_at(roof, center, u, reach):
    return next(
        (s for s in intervals(roof, center, u, reach) if s[0] <= 0.02 and s[1] >= -0.02), None
    )


def sample(field, xy):
    # OpenCV's remapping kernel limits the width of a single flattened array.
    addr = np.asarray(xy)
    pts = addr.reshape(-1, 2)
    if len(pts) <= 26000:
        return base.sample(field, addr)
    return np.concatenate(
        [base.sample(field, pts[i : i + 26000]) for i in range(0, len(pts), 26000)]
    ).reshape(addr.shape[:-1])


class Frame(base.Frame):
    def __init__(self, image, roof, g):
        super().__init__(image, roof, g)
        self.reach = float(np.linalg.norm(self.size) * g + 2.0)
        mask = np.zeros(self.light.shape, np.uint8)
        cv2.fillPoly(mask, [np.rint(roof.exterior.coords).astype(np.int32)], 1)
        for ring in roof.interiors:
            cv2.fillPoly(mask, [np.rint(ring.coords).astype(np.int32)], 0)
        inside = cv2.distanceTransform(mask, cv2.DIST_L2, 5) * g
        outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5) * g
        self.rim_distance = inside - outside
        self.mask = mask.astype(np.float32)
        n, components = cv2.connectedComponents((self.foliage > 0.5).astype(np.uint8))
        exterior = np.bincount(components[(outside > 0.32) & (outside < 4)], minlength=n) * g * g
        at_eave = np.bincount(components[(inside > 0) & (inside < 1.5)], minlength=n) * g * g
        crosses = (exterior >= 0.42) & (at_eave >= 0.20)
        crosses[0] = False
        self.crown = crosses[components].astype(np.float32)
        self.crown_distance = (
            cv2.distanceTransform((self.crown == 0).astype(np.uint8), cv2.DIST_L2, 5) * g
        )
        detected = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(
            (self.light * 255).astype(np.uint8)
        )[0]
        seg = np.empty((0, 2, 2)) if detected is None else detected.reshape(-1, 2, 2) * g
        lengths, _ = base.axes(seg)
        if len(seg):
            good = (lengths >= 0.95) & (sample(self.rim_distance, seg.mean(1) / g) > -0.12)
            seg = seg[np.flatnonzero(good)[np.argsort(-lengths[good])[:140]]]
        self.observed = seg
        self.observed_length, self.observed_dir = base.axes(seg)

    def axis_proposals(self, seed):
        center = seed.mean(0)
        length, u = base.axes(seed[None])
        length, u = length[0], u[0]
        out = []

        def put(c, v, source):
            if np.dot(v, u) < 0:
                v = -v
            offset = (c - center) @ normal(v)
            if (v @ u) < 0.938 or abs(offset) > min(3.6, max(1.3, 0.65 * length)):
                return
            origin = center + offset * normal(v)
            if any(v @ a > 0.9995 and abs((origin - b) @ normal(a)) < 0.14 for b, a, _ in out):
                return
            out.append((origin, v, source))

        put(center, u, 0)
        # Each pair of long parallel sides can support a crest along the middle of this wing.
        direction = self.axes.copy()
        across = abs(direction @ u) < 0.60
        direction[across] = normal(direction[across])
        for ix in np.argsort(-self.lengths):
            v = direction[ix]
            if abs(v @ u) < 0.945 or self.lengths[ix] < 1.4:
                continue
            put(center, v, 1)
            wing = span_at(self.roof, center, normal(v), self.reach)
            if wing:
                put(center + normal(v) * np.mean(wing), v, 2)
            if len(out) >= 6:
                break
        if len(self.observed):
            v = self.observed_dir
            offset = abs(((self.observed.mean(1) - center) * normal(v)).sum(1))
            h = (self.observed - center) @ u
            gap = np.maximum(0.0, np.maximum(h.min(1) - 0.5 * length, -0.5 * length - h.max(1)))
            valid = (abs(v @ u) > 0.956) & (offset < 3.4) & (gap <= 2.8)
            strength = self.observed_length / (1 + 0.45 * offset + 0.55 * gap)
            for i in np.flatnonzero(valid)[np.argsort(-strength[valid])[:9]]:
                put(self.observed[i].mean(0), v[i], 3)
                if len(out) >= 10:
                    break
        return out

    def stops(self, center, u, span, seed, other):
        lo, hi = span
        n = normal(u)
        cuts = [(float(lo), End.EAVE, 0.0), (float(hi), End.EAVE, 0.0)]
        # A convex outside corner and a re-entrant corner each suggest the
        # intersection of two pitched planes. Pair independent corner rays when possible.
        vertices = self.edges[:, 0]
        bis = self.outward + np.roll(self.outward, 1, axis=0)
        bis = -bis / np.maximum(np.linalg.norm(bis, axis=1)[:, None], 1.0e-8)
        den = cross(np.broadcast_to(u, bis.shape), bis)
        nonparallel = abs(den) > 0.20
        t = np.divide(
            cross(vertices - center, bis), den, out=np.full(len(den), -1e4), where=nonparallel
        )
        h = np.divide(
            cross(vertices - center, u), den, out=np.full(len(den), -1e4), where=nonparallel
        )
        stations = t[nonparallel & (h > 0.25) & (h < 16) & (t > lo + 0.22) & (t < hi - 0.22)]
        for v in stations:
            near = stations[abs(stations - v) < 0.45]
            cuts.append((float(np.mean(near)), End.HIP, 0.0 if len(near) > 1 else 1.1))

        def contacts(segments, kind, reach):
            if not len(segments):
                return
            a = segments[:, 0]
            sizes, v = base.axes(segments)
            den = cross(np.broadcast_to(u, v.shape), v)
            ok = abs(den) > 0.27
            t = np.divide(cross(a - center, v), den, out=np.full(len(v), -1e4), where=ok)
            h = np.divide(cross(a - center, u), den, out=np.full(len(v), -1e4), where=ok)
            gap = np.maximum(0.0, np.maximum(-h, h - sizes))
            # Short image texture is never a sufficient structural stop.
            near = np.linalg.norm(segments - (center + t[:, None] * u)[:, None], axis=-1).min(1)
            ok &= (
                (gap < reach)
                & (lo + 0.2 < t)
                & (t < hi - 0.2)
                & (sizes > (1.5 if kind == End.IMAGE else 0.7))
            )
            for i in np.flatnonzero(ok):
                cuts.append((float(t[i]), kind, float(gap[i] + 0.25 * min(near[i], 4))))
            # A gable step can terminate a visible crest even when its end is
            # parallel to the incoming one. Use its observed endpoint as a competing stop.
            aligned = abs(v @ u) > 0.97
            for i in np.flatnonzero(aligned & (sizes > 1.8)):
                for pt in segments[i]:
                    across = abs((pt - center) @ n)
                    station = (pt - center) @ u
                    if across < 0.39 and lo + 0.18 < station < hi - 0.18:
                        cuts.append((float(station), kind, float(across + 0.45)))

        contacts(other, End.FOLD, 1.0)
        contacts(self.observed, End.IMAGE, 0.47)
        seed_stations = (seed - center) @ u
        mid = float(np.mean(seed_stations))

        def side(left):
            current = seed_stations[0 if left else 1]
            values = [(float(current), End.SEED, 0.0)] if lo - 0.15 <= current <= hi + 0.15 else []
            candidates = [q for q in cuts if (q[0] < mid - 0.22 if left else q[0] > mid + 0.22)]
            for kind, nslots in ((End.EAVE, 1), (End.FOLD, 3), (End.HIP, 2), (End.IMAGE, 2)):
                subset = sorted(
                    (s for s in candidates if s[1] == kind),
                    key=lambda s: s[2] + 0.025 * abs(s[0] - current),
                )
                selected = 0
                for q in subset:
                    if any(abs(p[0] - q[0]) < 0.19 for p in values):
                        continue
                    values.append(q)
                    selected += 1
                    if selected == nslots:
                        break
            return values

        return side(True), side(False)

    def propose(self, lines, slot):
        seed = base.path(lines[slot]) * self.g
        if seed.shape != (2, 2) or np.linalg.norm(seed[1] - seed[0]) < 0.8:
            return None
        graph = np.asarray(
            [
                base.path(v) * self.g
                for j, v in enumerate(lines)
                if j != slot and len(v["points"]) == 2
            ],
            dtype=float,
        ).reshape(-1, 2, 2)
        paths = [seed]
        codes = [(0, End.SEED, End.SEED)]
        prior = seed.copy()
        for z in reversed(lines[slot].get("inferredEnds", [])):
            if z.get("end") in (0, 1) and z.get("previousTip") is not None:
                prior[z["end"]] = np.asarray(z["previousTip"]) * self.g
        if np.linalg.norm(prior - seed) > 0.12:
            paths.append(prior)
            codes.append((0, End.EARLIER, End.EARLIER))
        seen = {tuple(np.rint(p.flatten() / 0.16).astype(int)) for p in paths}
        for center, u, origin in self.axis_proposals(seed):
            span = span_at(self.roof, center, u, self.reach)
            if not span:
                continue
            a, b = self.stops(center, u, span, seed, graph)
            for left in a:
                for right in b:
                    if right[0] - left[0] < max(1.1, 0.26 * np.linalg.norm(seed[1] - seed[0])):
                        continue
                    # Image texture on both sides, without a structural anchor,
                    # is not a new full-roof proposal.
                    if left[1] == right[1] == End.IMAGE:
                        continue
                    p = center + np.array([left[0], right[0]])[:, None] * u
                    if (p / self.g < 0.5).any() or (p / self.g > self.size - 1.5).any():
                        continue
                    key = tuple(np.rint(p.flatten() / 0.16).astype(int))
                    if key in seen:
                        continue
                    paths.append(p)
                    codes.append((origin, left[1], right[1]))
                    seen.add(key)
        p = np.stack(paths)
        c = np.asarray(codes)
        x = np.concatenate(
            [
                self.describe(q, seed, graph, cc, lines[slot])
                for q, cc in zip(
                    np.array_split(p, max(1, int(np.ceil(len(p) / 160)))),
                    np.array_split(c, max(1, int(np.ceil(len(p) / 160)))),
                    strict=True,
                )
            ]
        )
        return p, c, x

    def describe(self, p, seed, others, codes, line):
        size, u = base.axes(p)
        n = normal(u)
        base_len, base_u = base.axes(seed[None])
        base_n = normal(base_u[0])
        center = p.mean(1)
        movement = ((p - seed) * base_u).sum(-1)
        features = [
            size,
            np.full(len(p), base_len[0]),
            size / base_len,
            abs(u @ base_u[0]),
            abs((center - seed.mean(0)) @ base_n),
            abs((p - seed) @ base_n).max(1),
            movement.min(1),
            movement.max(1),
            np.linalg.norm(p - seed, axis=2).max(1),
            *[codes[:, 0] == k for k in range(4)],
            *[(codes[:, 1:] == k).sum(1) for k in End],
            np.full(len(p), float(line.get("score", 0.5))),
            np.full(len(p), self.roof.area),
            np.full(len(p), len(self.edges)),
            np.full(len(p), self.roof.area / self.roof.convex_hull.area),
        ]

        def at(field, pts):
            return sample(field, pts / self.g)

        t = np.linspace(0.07, 0.93, 27)
        stations = p[:, 0, None] + t[None, :, None] * (p[:, 1, None] - p[:, 0, None])
        crown = at(self.crown, stations)
        rim = at(self.rim_distance, p)
        features.extend(
            [
                np.min(abs(rim), 1),
                np.max(abs(rim), 1),
                rim.min(1),
                crown.mean(1),
                at(self.crown_distance, stations).min(1),
                at(self.mask, stations).mean(1),
            ]
        )
        center_gray = at(self.light, stations)
        for width in (0.18, 0.46, 0.95):
            a = stations - width * n[:, None]
            b = stations + width * n[:, None]
            valid = (at(self.crown, a) < 0.5) & (at(self.crown, b) < 0.5)
            count = np.maximum(valid.sum(1), 1)
            left, right = at(self.light, a), at(self.light, b)
            jump = left - right
            signed = abs((jump * valid).sum(1) / count)
            mag = (abs(jump) * valid).sum(1) / count
            peak = center_gray - (left + right) * 0.5
            parallel = []
            for off in (-0.90, 0.90):
                delta = at(self.light, a + off * n[:, None]) - at(self.light, b + off * n[:, None])
                parallel.append(abs((delta * valid).sum(1) / count))
            features.extend(
                [
                    valid.mean(1),
                    signed,
                    mag,
                    signed / (mag + 0.025),
                    (abs(peak) * valid).sum(1) / count,
                    signed - np.max(parallel, axis=0),
                ]
            )
        # Estimate the relative widths of both roof faces along the whole ridge.
        centers = p[:, 0, None] + np.array([0.22, 0.50, 0.78])[None, :, None] * (
            p[:, 1, None] - p[:, 0, None]
        )
        reach = np.linspace(0.16, min(24, self.reach), 56)
        sides = []
        for sign in (-1, 1):
            grid = centers[:, :, None] + sign * reach[None, None, :, None] * n[:, None, None]
            outside = at(self.mask, grid) < 0.5
            sides.append(
                reach[np.argmax(outside, axis=2)] * outside.any(2) + reach[-1] * (~outside.any(2))
            )
        widths = sides[0] + sides[1]
        balance = abs(sides[0] - sides[1]) / np.maximum(widths, 0.01)
        features.extend(
            [widths.mean(1), widths.std(1), balance.mean(1), balance.min(1), balance.max(1)]
        )
        if len(others):
            other_size, other_u = base.axes(others)
            dist = np.linalg.norm(
                p[:, :, None, None, :] - others[None, None, :, :, :], axis=-1
            ).min(-1)
            angles = abs(u @ other_u.T)
            for j in (0, 1):
                separated = np.where(angles < 0.93, dist[:, j], 25.0)
                features.extend([separated.min(1).clip(0, 10), (separated < 0.42).sum(1)])
            visible = cross((others[None, :, 0] - p[:, None, 0]), other_u[None])
            den = cross(u[:, None], other_u[None])
            ss = np.divide(visible, den, where=abs(den) > 0.28, out=np.full_like(den, -100.0))
            hh = np.divide(
                cross(others[None, :, 0] - p[:, None, 0], u[:, None]),
                den,
                where=abs(den) > 0.28,
                out=np.full_like(den, -100.0),
            )
            features.append(
                (
                    (ss > 0.42)
                    & (ss < size[:, None] - 0.42)
                    & (hh > 0.20)
                    & (hh < other_size - 0.20)
                ).sum(1)
            )
        else:
            features.extend(
                [
                    np.full(len(p), 10),
                    np.zeros(len(p)),
                    np.full(len(p), 10),
                    np.zeros(len(p)),
                    np.zeros(len(p)),
                ]
            )
        # For each terminal, compare the seam before and after the proposed stop.
        # Clear shoulders on either side retain a vote when the centre is obscured.
        end_features = []
        for j, sgn in ((0, -1), (1, 1)):
            o = p[:, j, None, :]
            xyz = (
                o
                + sgn * np.array([-1.15, -0.7, -0.28, 0.25, 0.64, 1.12])[None, :, None] * u[:, None]
            )
            delta = at(self.light, xyz - 0.40 * n[:, None]) - at(
                self.light, xyz + 0.40 * n[:, None]
            )
            ridge = abs(delta[:, :3].mean(1))
            beyond = abs(delta[:, 3:].mean(1))
            center = o + np.linspace(-2.2, 2.2, 11)[None, :, None] * n[:, None]
            rear, front = center - sgn * 0.38 * u[:, None], center + sgn * 0.38 * u[:, None]
            clear = (at(self.crown, rear) < 0.5) & (at(self.crown, front) < 0.5)
            jump = at(self.light, rear) - at(self.light, front)
            strength = abs((jump * clear).sum(1) / np.maximum(1, clear.sum(1)))
            end_features.append(
                np.stack([ridge, beyond, ridge - beyond, strength, clear.mean(1)], axis=1)
            )
        features.extend(np.minimum(*end_features).T)
        features.extend(np.maximum(*end_features).T)
        return np.stack(features, axis=1).astype("float32")
