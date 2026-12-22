"""Choose the end of an existing ridge from its visible roof wing and nearby fold junctions."""

from functools import cached_property

import cv2
import numpy as np
from shapely.geometry import LineString, Point

from . import vicmap_photographed_eave as photographed
from .vicmap_ridge_continuation import axes, distances_on_ray, path, sample


class Wing(photographed.Frame):
    def __init__(self, image, roof, g):
        super().__init__(image, roof, g)
        self.mask = np.zeros(self.light.shape, np.uint8)
        cv2.fillPoly(self.mask, [np.rint(roof.exterior.coords).astype(np.int32)], 1)
        for ring in roof.interiors:
            cv2.fillPoly(self.mask, [np.rint(ring.coords).astype(np.int32)], 0)
        self.mask = self.mask.astype(np.float32)

    @cached_property
    def material(self):
        """Estimate roof appearance from the exposed interior of this photograph."""
        core = cv2.distanceTransform(self.mask.astype(np.uint8), cv2.DIST_L2, 5) * self.g
        outer = cv2.distanceTransform((1 - self.mask).astype(np.uint8), cv2.DIST_L2, 5) * self.g
        lab = cv2.cvtColor((self.color * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
        bins = (lab.astype(int) // 16).clip(0, 15)
        ids = (bins[:, :, 0] * 16 + bins[:, :, 1]) * 16 + bins[:, :, 2]
        hist = []
        for region in ((core > 1.0) & (self.foliage < 0.5), (outer > 0.65) & (outer < 5.2)):
            prob = np.bincount(ids[region], minlength=4096).reshape(16, 16, 16).astype(float)
            from scipy.ndimage import gaussian_filter

            prob = gaussian_filter(prob, (0.65, 0.52, 0.52)) + 0.015
            hist.append(prob / prob.sum())
        odds = np.log(hist[0]) - np.log(hist[1])
        return np.tanh(odds[tuple(bins.transpose(2, 0, 1))] / 2).astype(np.float32)

    def interior(self, lines, slot, end):
        """Look forward *inside* the wing when the existing ridge stops before its mapped eave."""
        p = path(lines[slot]) * self.g
        o = p[end]
        u = o - p[1 - end]
        length = np.linalg.norm(u)
        if length < 2.25 or not self.roof.covers(Point(o)):
            return []
        u /= length
        limit = min(7.0, 0.86 * length)
        exits = distances_on_ray(o, u, self.roof.boundary, limit)
        limit = min([limit] + [t for t in exits if t > 0.06])
        if limit < 0.50:
            return []
        corridor = o + np.linspace(0, limit, 22)[:, None] * u
        if sample(self.distance, corridor / self.g).min() > 1.65:
            return []
        contacts = []
        reach = limit + 0.08
        for i, fold in enumerate(lines):
            if i == slot:
                continue
            q = path(fold) * self.g
            if len(q) != 2:
                continue
            sizes, direction = axes(q[None])
            if sizes[0] < 0.28:
                continue
            seg = LineString(q)
            lateral = abs((q - o) @ (u[::-1] * [-1, 1]))
            along = (q - o) @ u
            if abs(direction[0] @ u) > 0.96:
                if lateral.max() < 0.48 and along.min() < reach and along.max() > 0.30:
                    return []
                continue
            if seg.distance(Point(o)) < 0.28:
                return []
            for s in distances_on_ray(o, u, seg, reach):
                if s > 0.10:
                    reach = min(reach, s + 0.06)
            if fold["kind"] in ("hip", "valley"):
                for z in np.flatnonzero(
                    (lateral < 0.30) & (along > 0.48) & (along <= limit + 0.05)
                ):
                    contacts.append((along[z], i, direction[0]))
        candidates = []
        for t, i, direction in contacts:
            other = [
                s
                for s, j, v in contacts
                if i != j and abs(s - t) < 0.40 and abs(v @ direction) < 0.93
            ]
            if other:
                d = float(np.mean([t, *other]))
                if d <= reach and not any(abs(d - q["distanceM"]) < 0.25 for q in candidates):
                    candidates.append(self.anchor(o, u, d, "junction"))
        for t in exits[:1]:
            if 0.50 <= t <= reach and self.roof.exterior.distance(Point(o + t * u)) < 0.06:
                tip = o + t * u
                i = min(
                    range(len(self.edges)),
                    key=lambda j: LineString(self.edges[j]).distance(Point(tip)),
                )
                if self.lengths[i] >= 1.05 and self.outward[i] @ u > 0.55:
                    candidates.append(self.anchor(o, u, t, "rim", i))
        return candidates

    def anchor(self, o, u, d, mode, edge=-1):
        tip = o + d * u
        return dict(
            tip=(tip / self.g).tolist(),
            oldTip=(o / self.g).tolist(),
            distanceM=float(d),
            projectedM=float(d),
            mode=mode,
            edge=edge,
        )

    def perimeter_registration(self, o, u, d):
        """Compare the alignment of both end hypotheses with exposed eaves elsewhere on this roof."""
        phase = np.linspace(0.09, 0.91, 15)
        # Favour long eaves facing along or across the ridge. Exclude the notch
        # under investigation so its shape cannot vote for its own reconstruction.
        usable = np.flatnonzero(self.lengths > 1.15)
        if not len(usable):
            return np.zeros(64)
        usable = usable[np.argsort(self.lengths[usable])[-36:]]
        e = self.edges[usable]
        normal = self.outward[usable]
        length = self.lengths[usable]
        support = e[:, 0, None, :] + (e[:, 1] - e[:, 0])[:, None, :] * phase[None, :, None]
        corridor = np.linalg.norm(support - o, axis=-1) > max(2.3, 0.85 * d)
        shifts = np.unique(np.r_[np.arange(-4.2, 2.21, 0.22), -d, 0.0])
        centers = support[None] + shifts[:, None, None, None] * u
        edge = np.zeros(centers.shape[:-1])
        clear = np.ones(centers.shape[:-1], bool)
        for pad in (0.19, 0.46):
            a, b = (
                (centers - pad * normal[None, :, None, :]) / self.g,
                (centers + pad * normal[None, :, None, :]) / self.g,
            )
            clear &= ((a > 1) & (a < self.size - 2) & (b > 1) & (b < self.size - 2)).all(-1)
            clear &= (sample(self.foliage, a) < 0.55) & (sample(self.foliage, b) < 0.55)
            difference = np.stack(
                [
                    sample(self.color[:, :, ch], a) - sample(self.color[:, :, ch], b)
                    for ch in range(3)
                ],
                -1,
            )
            edge += 0.5 * np.minimum(0.40, np.linalg.norm(difference, axis=-1) / np.sqrt(3))
        count = (clear * corridor).sum(2)
        profile = (edge * clear * corridor).sum(2) / np.maximum(count, 1) * np.minimum(count / 7, 1)
        centered, retracted = abs(shifts) < 0.39, abs(shifts + d) < 0.39
        behind = ((support.mean(1) - o) @ u) < -max(2.5, d)
        angle = normal @ u
        result = []
        # A second view tests a transition from this photographed roof's own
        # material to its surroundings. Shadows and internal seams can be strong
        # brightness edges without being an eave.
        margin = 0.65 * normal[None, :, None, :]
        in_material = sample(self.material, (centers - margin) / self.g)
        out_material = sample(self.material, (centers + margin) / self.g)
        inside_clear = sample(self.foliage, (centers - margin) / self.g) < 0.5
        valid = inside_clear * corridor
        material_profile = (
            ((in_material - out_material) * valid).sum(2)
            / np.maximum(valid.sum(2), 1)
            * np.minimum(valid.sum(2) / 6, 1)
        )
        for mask in (angle > 0.52, angle < -0.52, behind & (abs(angle) > 0.38), abs(angle) > 0.45):
            w = np.minimum(length, 10.0) * mask
            for evidence in (profile, material_profile):
                combined = (evidence * w).sum(1) / max(w.sum(), 1.0)
                origin, nearer = combined[centered].max(), combined[retracted].max()
                per = evidence[centered].max(0) - evidence[retracted].max(0)
                useful = w * (evidence.max(0) > 0.05)
                pos = shifts[np.argmax(combined)]
                result.extend(
                    [
                        origin,
                        nearer,
                        origin - nearer,
                        (per * useful).sum() / max(useful.sum(), 1),
                        (useful * (per > 0.025)).sum() / max(useful.sum(), 1),
                        abs(pos) / max(d, 0.5),
                        abs(pos + d) / max(d, 0.5),
                        float(w.sum()),
                    ]
                )
        return result

    def profile_wing(self, line, end, q):
        """Compare a near and a distant roof end across both shoulders, using only visible lanes."""
        p = path(line) * self.g
        o = p[end]
        length = np.linalg.norm(o - p[1 - end])
        u = (o - p[1 - end]) / length
        n = u[::-1] * [-1, 1]
        d = q["distanceM"]
        mode = q["mode"]
        normal = self.outward[q["edge"]] if q["edge"] >= 0 else u
        tangent = np.array([-normal[1], normal[0]])
        if tangent @ n < 0:
            tangent = -tangent
        # A shoulder is sampled all the way to the side of this wing. Samples
        # outside the roof upstream cannot vote, even if a neighbour has a parallel eave.
        width = np.linspace(-12, 12, 65)
        shoulder = o + width[:, None] * tangent
        behind = np.linspace(-min(0.82 * length, 8), -min(0.22 * length, 1.65), 9)
        seeds = shoulder[None] + behind[:, None, None] * u
        inside = sample(self.mask, seeds / self.g).mean(0)
        lanes = inside > 0.67
        long = np.linspace(-1.1, d + 1.1, max(22, int((d + 2.2) / 0.12)))
        grid = shoulder[None] + long[:, None, None] * u
        vis = np.ones(grid.shape[:2], dtype=bool)
        cross = []
        for pad in (0.18, 0.46, 0.78):
            a, b = (grid - pad * normal) / self.g, (grid + pad * normal) / self.g
            vis &= (sample(self.foliage, a) < 0.55) & (sample(self.foliage, b) < 0.55)
            vis &= (np.minimum(a, b) > 1).all(-1) & (np.maximum(a, b) < self.size - 2).all(-1)
            delta = np.stack(
                [sample(self.color[:, :, k], a) - sample(self.color[:, :, k], b) for k in range(3)],
                axis=-1,
            )
            cross.append(delta)
        cross = np.stack(cross)
        strength = np.linalg.norm(cross, axis=-1).mean(0) / np.sqrt(3)
        near, far = abs(long) <= 0.38, abs(long - d) <= 0.38
        q25 = np.clip(cross.mean((0, 3)), -0.26, 0.26)
        features = [
            length,
            d,
            d / length,
            self.g,
            *[float(mode == k) for k in ("mapped", "photographed", "rim", "junction")],
            normal @ u,
            self.roof.area / (length + d) ** 2,
            lanes.sum() * (width[1] - width[0]),
            q.get("twoFlanks", False),
            q.get("edgeStrength", 0.0),
            q.get("alignedFraction", 0.0),
            q.get("newFlankContrast", 0.0),
            q.get("oldFlankContrast", 0.0),
            q.get("photoOffsetM", 0.0),
            self.lengths[q["edge"]] if q["edge"] >= 0 else 0.0,
        ]
        for subset in (width < -0.45, width > 0.45, abs(width) > 2, abs(width) <= 2):
            keep = vis & (lanes & subset)[None]
            count = keep.sum(1)
            scale = np.maximum(count, 1)
            level = (np.minimum(strength, 0.36) * keep).sum(1) / scale
            signed = abs((q25 * keep).sum(1) / scale)
            profile = (level + signed) * np.minimum(1, count / 4)
            win = long[np.argmax(profile)]
            lane_scores = strength * keep
            lane_best = long[np.argmax(lane_scores, axis=0)]
            use = lane_scores.max(0) > 0.065
            a, b = profile[near].max(), profile[far].max()
            features.extend(
                [
                    keep.mean(),
                    a,
                    b,
                    b - a,
                    profile.max(),
                    abs(win) / d,
                    abs(win - d) / d,
                    np.mean(abs(lane_best[use]) < 0.50) if use.any() else 0,
                    np.mean(abs(lane_best[use] - d) < 0.50) if use.any() else 0,
                ]
            )

        # Compare the two plane colours with the same exposed shoulder upstream.
        def colors(xy):
            return np.stack([sample(self.color[:, :, k], xy / self.g) for k in range(3)], -1)

        ref = np.median(colors(seeds), axis=0)
        for lo, hi in ((-1.25, -0.3), (0.12 * d, 0.88 * d), (d + 0.35, d + 1.35)):
            pts = shoulder[None] + np.linspace(lo, hi, 7)[:, None, None] * u
            clear = (sample(self.foliage, pts / self.g) < 0.5) & lanes[None]
            err = np.linalg.norm(colors(pts) - ref[None], axis=-1)
            for half in (width < -0.3, width > 0.3):
                vals = err[clear & half[None]]
                features.extend(
                    [np.median(vals) if len(vals) else 0, np.mean(vals < 0.135) if len(vals) else 0]
                )
        features.extend(self.incoming_planes(o, u, length))
        features.extend(self.face_agreement(o, u, d, length))
        mid = o + np.linspace(0, d, 17)[:, None] * u
        features.extend(
            [sample(self.distance, mid / self.g).min(), sample(self.foliage, mid / self.g).mean()]
        )
        features.extend(self.perimeter_registration(o, u, d))
        return np.asarray(features, dtype=np.float32)

    def options(self, lines, slot, end, old_options=None):
        if lines[slot]["kind"] != "ridge" or len(lines[slot]["points"]) != 2:
            return []
        ops = self.proposals(lines, slot, end) if old_options is None else old_options
        ops = [dict(q) for q in ops] + self.interior(lines, slot, end)
        for q in ops:
            q["wing"] = self.profile_wing(lines[slot], end, q)
        return ops
