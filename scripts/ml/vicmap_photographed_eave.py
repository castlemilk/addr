"""Continue an existing ridge to an eave supported by the exposed flanks of the roof."""

import cv2
import numpy as np
from shapely.geometry import LineString, Point

from . import vicmap_ridge_continuation as base


def strip_stats(jump, visible):
    """Measure an edge over a strip of pixels without counting an occluding crown as negative evidence."""
    valid = visible > 0.45
    if valid.sum() < 3:
        return np.zeros(7)
    a = jump[valid]
    polarity = np.sign(np.median(a))
    return np.array(
        [
            valid.mean(),
            abs(np.median(a)),
            np.mean(abs(a)),
            abs(np.mean(a)),
            np.mean(a * polarity > 0.025),
            np.quantile(abs(a), 0.25),
            np.quantile(abs(a), 0.75),
        ]
    )


class Frame(base.Frame):
    def __init__(self, image, roof, g):
        super().__init__(image, roof, g)
        self.photo = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        self.color = cv2.GaussianBlur(self.photo, (0, 0), 0.65)
        self.texture = np.sqrt(
            np.maximum(0, cv2.blur(self.light**2, (5, 5)) - cv2.blur(self.light, (5, 5)) ** 2)
        )

    def ray(self, lines, slot, end):
        line = lines[slot]
        if line["kind"] != "ridge" or len(line["points"]) != 2:
            return None
        pts = base.path(line) * self.g
        o = pts[end]
        length = np.linalg.norm(o - pts[1 - end])
        limit = min(6.4, 0.96 * length)
        if (
            length < 2.25
            or self.roof.boundary.distance(Point(o)) > 1.65
            or not self.roof.buffer(0.09).covers(Point(o))
        ):
            return None
        u = (o - pts[1 - end]) / length
        exits = base.distances_on_ray(o, u, self.roof.exterior, limit)
        if (
            not exits
            or exits[0] > 1.7
            or base.sample(self.distance, np.stack([o, o + exits[0] * u]) / self.g).min() > 3.25
        ):
            return None
        limit = min([limit] + [s - 0.10 for s in exits[1:] if s > exits[0] + 0.15])
        for hole in self.roof.interiors:
            crossings = base.distances_on_ray(o, u, hole, limit)
            if crossings:
                limit = min(limit, crossings[0] - 0.12)
        junctions = 0
        for i, z in enumerate(lines):
            if i == slot:
                continue
            q = base.path(z) * self.g
            sizes, d = base.axes(q[None])
            if sizes[0] < 0.25:
                continue
            seg = LineString(q)
            at_end = np.linalg.norm(q - o, axis=1).min()
            alignment = abs(u @ d[0])
            if alignment < 0.94 and seg.distance(Point(o)) < 0.24:
                if at_end > 0.42:
                    return None
                junctions += int(at_end < 0.32)
            s = (q - o) @ u
            if (
                alignment > 0.96
                and np.max(abs((q - o) @ (u[::-1] * [-1, 1]))) < 0.48
                and s.min() < limit
                and s.max() > 0.45
            ):
                return None
            hits = base.distances_on_ray(o, u, seg, limit)
            limit = min([limit] + [t + 0.04 for t in hits if t > 0.23])
        if junctions >= 2 or limit < 0.5:
            return None
        return o, u, length, exits[0], limit, junctions

    def cross(self, coords, normal, width):
        inside = (coords - width * normal) / self.g
        outside = (coords + width * normal) / self.g
        jump = base.sample(self.light, inside) - base.sample(self.light, outside)
        # Green garden outside is normal. Ignore lanes where the crown covers both samples.
        crown = np.minimum(base.sample(self.foliage, inside), base.sample(self.foliage, outside))
        margin = (np.minimum(inside, outside) > 1).all(-1) & (
            np.maximum(inside, outside) < self.size - 2
        ).all(-1)
        return jump, (1 - crown) * margin

    def registration(self, anchor, tangent, normal, span):
        """Trace the exposed edge in the native photo; fit offset and slope before extrapolating it."""
        ts = np.linspace(0.08 * span, 0.94 * span, 23)
        offsets = np.arange(-12, 13) * 0.065
        slopes = np.array([-0.14, -0.07, 0.0, 0.07, 0.14])
        h, s = np.meshgrid(offsets, slopes, indexing="ij")
        h, s = h.ravel(), s.ravel()
        centers = (
            anchor
            + ts[None, :, None] * tangent
            + (h[:, None] + s[:, None] * ts)[..., None] * normal
        )
        left, vis = self.cross(centers, normal, 0.18)
        wide, vw = self.cross(centers, normal, 0.36)
        narrow, _ = self.cross(centers, normal, max(0.065, 0.90 * self.g))
        w = (vis * vw > 0.45).astype(float)
        # One sunlit panel seam must not outweigh the rest of the eave.
        polarity = np.sign((np.clip(left, -0.24, 0.24) * w).sum(1))[:, None]
        local = np.clip(polarity * left, -0.08, 0.27)
        broad = np.clip(polarity * wide, -0.10, 0.32)
        n = np.maximum(w.sum(1), 1)
        support = ((polarity * left > 0.026) * w).sum(1) / n
        fine = np.clip(polarity * narrow, -0.10, 0.52)
        quality = ((0.42 * fine + 0.40 * local + 0.18 * broad) * w).sum(1) / n * support
        quality[w.sum(1) < 8] = 0
        central = int(np.flatnonzero((h == 0) & (s == 0))[0])
        j = int(np.argmax(quality - 0.018 * abs(h) - 0.09 * abs(s)))
        return (
            float(h[j]),
            float(s[j]),
            np.array([quality[central], quality[j], support[j], w[j].mean(), polarity[j, 0]]),
        )

    def witness(self, center, tangent, normal, anchor_vec):
        # Compare the two roof-end hypotheses on the *same* lanes, including
        # the exposed side well away from the ridge and the tree-covered centre.
        positions = (np.linspace(-3.2, 3.2, 25), np.linspace(-1.1, 1.1, 15), anchor_vec)
        values = []
        for offsets in positions:
            pos = center + offsets[:, None] * tangent
            for width in (0.22, 0.52):
                jump, vis = self.cross(pos, normal, width)
                values.extend(strip_stats(jump, vis))
        return np.asarray(values)

    def body(self, o, u, distance):
        n = u[::-1] * [-1, 1]
        ds = np.array(
            [
                -1.8,
                -0.9,
                -0.3,
                0.20 * distance,
                0.60 * distance,
                0.85 * distance,
                distance + 0.65,
                distance + 1.25,
            ]
        )
        slots = np.r_[np.linspace(-2.3, -0.35, 7), np.linspace(0.35, 2.3, 7)]
        pts = o + ds[:, None, None] * u + slots[None, :, None] * n
        xy = pts / self.g
        rgb = np.stack([base.sample(self.color[:, :, k], xy) for k in range(3)], axis=-1)
        green = base.sample(self.foliage, xy)
        texture = base.sample(self.texture, xy)
        vals = []
        for sl in (slice(None, 7), slice(7, None)):
            pre = rgb[:3, sl].reshape(-1, 3)
            clear = green[:3, sl].flatten() < 0.55
            color = np.median(pre[clear] if clear.any() else pre, axis=0)
            for group in (slice(3, 6), slice(6, 8)):
                cur = rgb[group, sl].reshape(-1, 3)
                ok = green[group, sl].flatten() < 0.55
                delta = np.linalg.norm((cur[ok] if ok.any() else cur) - color, axis=-1)
                vals.extend(
                    [
                        ok.mean(),
                        np.median(delta),
                        np.quantile(delta, 0.75),
                        np.median(texture[group, sl]) - np.median(texture[:3, sl]),
                    ]
                )
        return vals

    def incoming_planes(self, o, u, length):
        """A real crest should separate two consistent faces upstream of the foliage."""
        n = u[::-1] * [-1, 1]
        centers = o + np.linspace(-0.87 * length, -min(0.48, length * 0.11), 29)[:, None] * u
        values = []
        for width in (0.35, 0.8, 1.55):
            levels, strengths = [], []
            for offset in (-1.5, 0.0, 1.5):
                a = (centers + (offset - width) * n) / self.g
                b = (centers + (offset + width) * n) / self.g
                valid = (base.sample(self.foliage, a) < 0.5) & (base.sample(self.foliage, b) < 0.5)
                delta = base.sample(self.light, a) - base.sample(self.light, b)
                stats = strip_stats(delta, valid)
                strengths.append(stats[1])
                if offset == 0:
                    levels.extend(stats)
                    for ch in range(3):
                        diff = base.sample(self.color[:, :, ch], a) - base.sample(
                            self.color[:, :, ch], b
                        )
                        levels.append(abs(np.median(diff[valid])) if valid.any() else 0.0)
            values.extend([*levels, strengths[1] - max(strengths[0], strengths[2])])
        return values

    def terminal_profile(self, o, u, d, tangent, normal, anchor_range):
        """Locate the dominant roof-to-background transition down each visible shoulder."""
        ds = np.linspace(-0.78, d + 0.78, max(18, int((d + 1.56) / 0.10)))
        a = np.r_[
            np.linspace(-4.0, -0.8, 13),
            np.linspace(0.8, 4.0, 13),
            np.linspace(anchor_range[0], anchor_range[-1], 13),
        ]
        coords = o + ds[:, None, None] * u + a[None, :, None] * tangent
        jump, v = self.cross(coords, normal, 0.24)
        large, w = self.cross(coords, normal, 0.49)
        inside = (coords - 0.26 * normal) / self.g
        outside = (coords + 0.26 * normal) / self.g
        rgb = np.stack(
            [
                base.sample(self.color[:, :, i], inside) - base.sample(self.color[:, :, i], outside)
                for i in range(3)
            ],
            axis=-1,
        )
        mag = np.linalg.norm(rgb, axis=-1) / np.sqrt(3.0)
        scores = []
        for group in (slice(0, 13), slice(13, 26), slice(26, 39), slice(0, 26)):
            ok = v[:, group] * w[:, group] > 0.45
            n = np.maximum(ok.sum(1), 1.0)
            sign = np.sign((np.clip(jump[:, group], -0.22, 0.22) * ok).sum(1))[:, None]
            strength = (
                (
                    0.50 * np.clip(sign * jump[:, group], -0.09, 0.30)
                    + 0.28 * np.clip(sign * large[:, group], -0.10, 0.34)
                    + 0.22 * np.minimum(0.30, mag[:, group])
                )
                * ok
            ).sum(1) / n
            strength *= np.minimum(1, ok.sum(1) / 6.0)
            winner = int(np.argmax(strength))
            near = np.abs(ds) < 0.49
            far = np.abs(ds - d) < 0.49
            lo, hi = strength[near].max(), strength[far].max()
            votes = np.argmax(np.where(ok, mag[:, group], 0), axis=0)
            useful = np.max(mag[:, group] * ok, axis=0) > 0.055
            closest = ds[votes[useful]]
            scores.extend(
                [
                    lo,
                    hi,
                    hi - lo,
                    ds[winner] / max(0.4, d),
                    strength[winner],
                    np.median(strength),
                    np.mean(abs(closest) < 0.52) if len(closest) else 0.0,
                    np.mean(abs(closest - d) < 0.52) if len(closest) else 0.0,
                    useful.mean(),
                ]
            )
        return scores

    def ridge_crop(self, o, u, length, d):
        # Orient every patch from the established ridge across the old stop to
        # the proposed end. The fixed rows allow the classifier to compare both.
        ds = np.r_[
            np.linspace(-min(0.90 * length, 5.2), 0, 16, endpoint=False),
            np.linspace(0, d, 16, endpoint=False),
            np.linspace(d, d + 2.3, 12),
        ]
        across = np.linspace(-4.2, 4.2, 40)
        normal = u[::-1] * [-1, 1]
        xy = (o + ds[:, None, None] * u + across[None, :, None] * normal) / self.g
        channels = [base.sample(self.color[:, :, k], xy) for k in range(3)]
        channels.append(base.sample(self.foliage, xy))
        return (np.stack(channels, axis=0) * 255).round().clip(0, 255).astype(np.uint8)

    def proposals(self, lines, slot, end):
        ray = self.ray(lines, slot, end)
        if ray is None:
            return []
        o, u, length, first, limit, junctions = ray
        norm = self.outward
        den = norm @ u
        t = np.divide(
            ((self.edges[:, 0] - o) * norm).sum(1),
            den,
            out=np.full(len(den), -1.0),
            where=den > 0.03,
        )
        landing = o + t[:, None] * u
        along = ((landing - self.edges[:, 0]) * self.axes).sum(1)
        excess = np.maximum(-along, along - self.lengths)
        ok = (
            (den > 0.53)
            & (self.lengths > 0.70)
            & (t > max(0.33, first + 0.12))
            & (t <= limit)
            & (excess > 0.015)
            & (excess < np.minimum(7.2, 3.0 * self.lengths + 0.70))
        )
        result = []
        planes = self.incoming_planes(o, u, length) if ok.any() else []
        for i in np.flatnonzero(ok):
            anchor = self.edges[i, 0 if along[i] < 0 else 1]
            tangent = self.axes[i] if along[i] < 0 else -self.axes[i]
            normal = norm[i]
            span = min(6.0, self.lengths[i])
            h, slope, fit = self.registration(anchor, tangent, normal, span)
            axis = normal - slope * tangent
            corrected = float(((anchor - o) @ axis + h) / (u @ axis))
            # A second stretch of eave collinear with the first can survive on the other flank.
            sides = (self.edges.mean(1) - landing[i]) @ tangent
            parallel = (
                (np.abs(self.axes @ tangent) > 0.979)
                & (self.outward @ normal > 0.94)
                & (abs(t - t[i]) < 0.35)
                & (self.lengths > 0.60)
            )
            two_sides = bool(np.any(parallel & (sides < 0)) and np.any(parallel & (sides > 0)))
            options = [("mapped", float(t[i]))]
            if (
                abs(corrected - t[i]) >= 0.09
                and abs(corrected - t[i]) <= 1.05
                and fit[1] > 0.025
                and fit[2] > 0.45
            ):
                options.append(("photographed", corrected))
            for mode, d in options:
                tip = o + d * u
                if (
                    not max(0.33, first + 0.10) < d <= limit
                    or (tip / self.g < 2).any()
                    or (tip / self.g > self.size - 3).any()
                ):
                    continue
                pos = o + np.linspace(0, d, 19)[:, None] * u
                across = u[::-1] * [-1, 1]
                veg = np.stack(
                    [
                        base.sample(self.foliage, (pos + w * across) / self.g)
                        for w in (-0.65, -0.28, 0.0, 0.28, 0.65)
                    ]
                )
                near = float(base.sample(self.distance, pos / self.g).min())
                if near > 2.2:
                    continue
                n = axis / np.linalg.norm(axis) if mode == "photographed" else normal
                tang = np.array([n[1], -n[0]])
                if tang @ tangent < 0:
                    tang = -tang
                anchor_range = (anchor - tip) @ tang + np.linspace(0.1 * span, 0.92 * span, 19)
                if mode == "photographed":
                    drawn_anchor = (
                        anchor + (h + 0.10 * span * slope) * normal + 0.10 * span * tangent
                    )
                    drawn_far = anchor + (h + 0.92 * span * slope) * normal + 0.92 * span * tangent
                else:
                    drawn_anchor = anchor + 0.10 * span * tangent
                    drawn_far = anchor + 0.92 * span * tangent
                near_stop = self.witness(o, tang, n, anchor_range)
                far_stop = self.witness(tip, tang, n, anchor_range)
                faces = self.face_agreement(o, u, d, length)
                x = np.r_[
                    length,
                    d,
                    d / length,
                    self.g,
                    first,
                    den[i],
                    self.lengths[i],
                    excess[i],
                    two_sides,
                    junctions,
                    near,
                    veg.mean(),
                    (veg.max(0) > 0.5).mean(),
                    fit,
                    mode == "photographed",
                    corrected - t[i],
                    h,
                    slope,
                    near_stop,
                    far_stop,
                    far_stop - near_stop,
                    self.body(o, u, d),
                    faces,
                    planes,
                    self.terminal_profile(o, u, d, tang, n, anchor_range),
                ]
                result.append(
                    dict(
                        end=end,
                        edge=int(i),
                        oldTip=(o / self.g).tolist(),
                        tip=(tip / self.g).tolist(),
                        distanceM=d,
                        projectedM=float(t[i]),
                        photoOffsetM=float(corrected - t[i]),
                        mode=mode,
                        twoFlanks=two_sides,
                        eavePixels=(np.stack([drawn_anchor, drawn_far]) / self.g).tolist(),
                        edgeStrength=float(fit[1]),
                        alignedFraction=float(fit[2]),
                        oldFlankContrast=float(near_stop[-6]),
                        newFlankContrast=float(far_stop[-6]),
                        patch=self.ridge_crop(o, u, length, d),
                        x=x,
                    )
                )
        return result
