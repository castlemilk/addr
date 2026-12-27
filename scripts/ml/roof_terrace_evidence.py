"""Image evidence for low-slope, pitched and mixed roofs in a common metric frame."""

import cv2
import numpy as np
from shapely.affinity import affine_transform


class RoofImage:
    def __init__(self, image, roof, g):
        left, top, right, bottom = roof.bounds
        pad = max(3, int(np.ceil(1.1 / g)))
        self.origin = np.maximum(np.floor([left, top]).astype(int) - pad, 0)
        hi = np.minimum(np.ceil([right, bottom]).astype(int) + pad + 1, image.size)
        span = hi - self.origin
        self.scale = min(g / 0.15, 1.6, 480 / max(span))
        self.g = g / self.scale
        cut = np.asarray(image.crop((*self.origin, *hi)).convert("RGB"))
        self.rgb = cv2.resize(
            cut,
            tuple(np.maximum(2, np.rint(span * self.scale).astype(int))),
            interpolation=cv2.INTER_AREA if self.scale <= 1 else cv2.INTER_LINEAR,
        )
        self.gray = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
        self._set_outline(roof)

    def with_outline(self, roof):
        """Keep this capture registered while measuring only the supplied part of a roof."""
        from copy import copy

        view = copy(self)
        view._set_outline(roof)
        return view

    def _set_outline(self, roof):
        self.roof = affine_transform(
            roof, [self.scale, 0, 0, self.scale, *(-self.origin * self.scale)]
        )
        self.ring = np.asarray(self.roof.exterior.coords[:-1])
        mask = np.zeros(self.gray.shape, np.uint8)
        cv2.fillPoly(mask, [np.rint(self.ring).astype(np.int32)], 1)
        for hole in self.roof.interiors:
            cv2.fillPoly(mask, [np.rint(hole.coords).astype(np.int32)], 0)
        self.distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3) * self.g
        self.edges = np.stack([self.ring, np.roll(self.ring, -1, axis=0)], axis=1)
        delta = self.edges[:, 1] - self.edges[:, 0]
        lengths = np.linalg.norm(delta, axis=1)
        angles = np.arctan2(delta[:, 1], delta[:, 0])
        self.axis = np.angle(np.sum(lengths * np.exp(4j * angles))) / 4
        native = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(self.gray)[0]
        self.segments = np.zeros((0, 2, 2), float)
        if native is not None:
            native = native.reshape(-1, 2, 2)
            length = np.linalg.norm(native[:, 1] - native[:, 0], axis=1) * self.g
            valid = self.sample(self.distance, native, [0], 9)[:, :, 0]
            self.segments = native[(length >= 1.05) & ((valid > 0.30).mean(axis=1) >= 0.75)]

    def sample(self, image, lines, offsets, count=25):
        """Perpendicular profiles at evenly spaced stations on each line, in metres."""
        # OpenCV 5.1 gives an empty array where earlier ones gave None for a photo with no lines in it.
        if not len(lines):
            return np.zeros((0, count, len(offsets), *image.shape[2:]), np.float32)
        d = lines[:, 1] - lines[:, 0]
        u = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        normal = u[:, ::-1] * [-1, 1]
        centres = lines[:, :1] + np.linspace(0.06, 0.94, count)[None, :, None] * d[:, None]
        xy = (
            centres[:, :, None]
            + normal[:, None, None] * (np.asarray(offsets) / self.g)[None, None, :, None]
        )
        xy = xy.astype(np.float32)
        mapped = cv2.remap(
            image,
            xy.reshape(len(lines), -1, 2),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return mapped.reshape(*xy.shape[:3], *image.shape[2:]).astype(np.float32)

    def alignment(self, lines):
        d = lines[:, 1] - lines[:, 0]
        return abs(np.sin(2 * (np.arctan2(d[:, 1], d[:, 0]) - self.axis)))

    def profiles(self, lines):
        p = self.sample(self.gray, lines, [-0.8, -0.45, -0.22, 0, 0.22, 0.45, 0.8])
        crest = p[:, :, 3] - np.maximum(p[:, :, 1], p[:, :, 5])
        dark = np.minimum(p[:, :, 1], p[:, :, 5]) - p[:, :, 3]
        change = p[:, :, 1] - p[:, :, 5]

        def across(v, cut):
            return np.maximum((v > cut).mean(axis=1), (v < -cut).mean(axis=1))

        gradient = np.abs(np.diff(p, axis=2)).max(axis=2)
        return np.column_stack(
            [
                np.median(crest, axis=1),
                np.median(dark, axis=1),
                np.abs(np.median(change, axis=1)),
                across(change, 14),
                np.maximum((crest > 12).mean(axis=1), (dark > 12).mean(axis=1)),
                np.median(gradient, axis=1),
                (gradient > 13).mean(axis=1),
                across(p[:, :, 0] - p[:, :, -1], 18),
                np.percentile(gradient, 25, axis=1),
                np.percentile(gradient, 80, axis=1),
            ]
        )

    def fold_features(self, lines):
        delta = lines[:, 1] - lines[:, 0]
        length = np.linalg.norm(delta, axis=1)
        u = delta[:, ::-1] * [-1, 1] / np.maximum(length[:, None], 1e-5)
        centre = self.profiles(lines)
        nearby = np.maximum.reduce(
            [centre, *[self.profiles(lines + t / self.g * u[:, None]) for t in (-0.30, 0.30)]]
        )
        outer = np.maximum.reduce(
            [self.profiles(lines + t / self.g * u[:, None]) for t in (-1.0, 1.0)]
        )
        return np.column_stack(
            [np.log1p(length * self.g), self.alignment(lines), centre, nearby, nearby - outer]
        )

    def relief_features(self):
        """Measure broad, opposing plane shading and convergent interior seams independent of roof colour."""
        g = self.g
        inside = self.distance > 0.55
        gray = self.gray.astype(np.float32)
        shade = cv2.GaussianBlur(gray, (0, 0), 0.62 / g)
        tones = shade[inside]
        if not len(tones):
            return np.zeros(24)
        contrast = np.percentile(tones, 85) - np.percentile(tones, 15)
        yy, xx = np.nonzero(inside)
        xy = np.column_stack((xx, yy))
        centre = np.median(xy, axis=0)
        xy = (xy - centre) * g
        x = [contrast]
        for phi in (self.axis, self.axis + np.pi / 2):
            axis = np.array([np.cos(phi), np.sin(phi)])
            proj = xy @ axis
            # Compare the two broad sides of the roof, also within each third of its length.
            along = xy @ np.array([-axis[1], axis[0]])
            cuts = np.quantile(along, [0, 1 / 3, 2 / 3, 1])
            differences = []
            for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
                strip = (along >= lo) & (along <= hi)
                a, b = np.quantile(proj[strip], [0.3, 0.7])
                differences.append(
                    np.median(tones[strip & (proj <= a)]) - np.median(tones[strip & (proj >= b)])
                )
            x.extend(
                [abs(np.mean(differences)), np.min(abs(np.array(differences))), np.std(differences)]
            )
        paths = self.segments
        area = max(self.roof.area * g * g, 1)
        if len(paths):
            lengths = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1) * g
            middle = self.sample(self.distance, paths, [0], 11)[:, :, 0]
            support = self.profiles(paths)
            diagonal = self.alignment(paths) > 0.5
            inner = (middle > 1).mean(axis=1) >= 0.60
            long = lengths > max(1.9, 0.11 * np.sqrt(area))
            for use in (inner & long, inner & long & diagonal, inner & long & ~diagonal):
                x.extend(
                    [
                        lengths[use].sum() / np.sqrt(area),
                        lengths[use].max(initial=0) / np.sqrt(area),
                    ]
                )
                for j in (2, 3, 5):
                    x.append(np.percentile(support[use, j], 75) if use.any() else 0)
            # Paired opposite contrasts at a central seam or converging hip ends carry
            # different evidence from an isolated upstand or rooftop equipment.
            edges = paths[inner & long]
            all_directions = []
            if len(edges) > 1:
                vectors = edges[:, 1] - edges[:, 0]
                vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
                near = (
                    np.linalg.norm(
                        edges[:, None, :, None, :] - edges[None, :, None, :, :], axis=4
                    ).min(axis=(2, 3))
                    * g
                )
                pairs = np.triu((near < 0.9) & (abs(vectors @ vectors.T) < 0.92), 1)
                all_directions = (abs(vectors @ vectors.T)[pairs]).tolist()
            x.extend([len(all_directions), sum(0.23 < v < 0.85 for v in all_directions)])
        else:
            x.extend([0] * 17)
        return np.asarray(x)

    def features(self):
        roof, g = self.roof, self.g
        use = self.distance >= max(0.45, 2 * g)
        if use.sum() < 24 or np.ptp(self.rgb.reshape(-1, 3), axis=0).max() <= 1:
            return None
        area, perim = roof.area * g * g, roof.length * g
        # GEOS tests degenerate rotating-caliper candidates on axis-aligned eaves.
        with np.errstate(divide="ignore", invalid="ignore"):
            rectangle_area = roof.minimum_rotated_rectangle.area
        if not np.isfinite(rectangle_area) or rectangle_area <= 0:
            return None
        gray = self.gray.astype(np.float32)
        rgb = self.rgb.astype(np.float32)[use]
        vals = [
            np.log1p(area),
            perim / np.sqrt(area),
            roof.area / roof.convex_hull.area,
            roof.area / rectangle_area,
            len(roof.simplify(0.4 / g).exterior.coords) - 1,
            len(roof.interiors),
        ]
        red, green, blue = rgb.T
        for x in (gray[use], green - red, blue - red, rgb.max(axis=1) - rgb.min(axis=1)):
            vals.extend(np.percentile(x, [10, 50, 90]))
        vals.extend(
            [
                (green > np.maximum(red, blue) + 7).mean(),
                (gray[use] < 54).mean(),
                (gray[use] > 190).mean(),
            ]
        )
        # Compare finish texture and broad changes of plane separately.
        for width in (0.18, 0.65, 1.45):
            blur = cv2.GaussianBlur(gray, (0, 0), width / g)
            residual = abs(gray[use] - blur[use])
            vals.extend(np.percentile(residual, [50, 80, 95]))
            gx, gy = (
                cv2.Sobel(blur, cv2.CV_32F, *order, ksize=3, scale=1 / 8)[use]
                for order in ((1, 0), (0, 1))
            )
            strength = np.hypot(gx, gy)
            diagonal = abs(np.sin(2 * (np.arctan2(gy, gx) - self.axis)))
            vals.extend(
                [
                    np.percentile(strength, 85),
                    (strength * diagonal).sum() / max(strength.sum(), 1),
                    np.mean(strength > 4),
                ]
            )
        lens = np.linalg.norm(self.edges[:, 1] - self.edges[:, 0], axis=1) * g
        rim = self.edges[lens > 1]
        if len(rim) == 0:
            return None
        # Bright upstands and their adjoining shadow often run along the eave on flat roofs.
        p = self.sample(gray, rim, [-0.80, -0.40, -0.18, 0, 0.18, 0.40, 0.80])
        band = p[:, :, 2:5].max(axis=2) - np.maximum(p[:, :, 0], p[:, :, -1])
        for x in (
            (band > 12).mean(axis=1),
            (band > 30).mean(axis=1),
            np.median(band, axis=1),
            np.median(p.max(axis=2) - p.min(axis=2), axis=1),
        ):
            vals.extend([np.average(x, weights=lens[lens > 1]), np.percentile(x, 75)])
        lines = self.segments
        length = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1) * g
        alignment = self.alignment(lines)
        obs = self.profiles(lines) if len(lines) else np.empty((0, 10))
        for chosen in (alignment < 0.32, alignment > 0.56):
            size, quality = length[chosen], obs[chosen]
            vals.extend([size.sum() / perim, size.max(initial=0) / np.sqrt(area), np.sum(size > 3)])
            if len(size):
                vals.extend(np.average(quality[:, :8], weights=size, axis=0))
            else:
                vals.extend([0] * 8)
        return np.asarray(vals, dtype=np.float32)
