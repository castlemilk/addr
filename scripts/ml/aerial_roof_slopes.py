"""Estimate surface slopes and opposing drainage from the original photograph and roof outline."""

from functools import lru_cache

import cv2
import numpy as np
from scipy.special import expit

from .aerial_valley_axes import BASE_IMAGE, DIGEST
from .direct_valleys import roof_chip
from .measured_valley_branches import sample

IMAGE = BASE_IMAGE.with_name("aerial-roof-slopes-v49.onnx")


@lru_cache(maxsize=2)
def weights(digest):
    import onnxruntime as ort

    if DIGEST(IMAGE) != digest:
        raise ValueError("Changed aerial roof slope weights")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(IMAGE), opts, providers=["CPUExecutionProvider"])


class Field:
    def __init__(self, photo, roof, g):
        chip, self.origin, step = roof_chip(photo, roof, g)
        self.scale = step * 2
        self.g = g
        x = np.ascontiguousarray(chip.transpose(2, 0, 1)[None], dtype="f4") / 255.0
        out = weights(DIGEST(IMAGE)).run(None, {"roof": x})[0][0]
        self.slope = out[:2]
        self.mask = chip[::2, ::2, 3] > 0
        self.seams = expit(out[2:]) * self.mask

    def profiles(self, paths):
        paths = np.asarray(paths)
        d = paths[:, 1] - paths[:, 0]
        u = d / np.linalg.norm(d, axis=1)[:, None].clip(1e-8)
        normal = u[:, ::-1] * [-1, 1]
        loc = (
            paths[:, :1] + np.linspace(0.13, 0.87, 11)[None, :, None] * d[:, None] - self.origin
        ) / self.scale
        results = []
        for width in (0.48, 0.92, 1.48):
            shift = normal[:, None] * width / (self.scale * self.g)
            outward = []
            for side in (1, -1):
                z = np.stack([sample(a, loc + side * shift) for a in self.slope], axis=-1)
                outward.append((z * (side * normal[:, None])).sum(-1))
            weak = np.minimum(*outward)
            difference = outward[0] + outward[1]
            results.extend(
                (
                    weak.mean(1),
                    np.quantile(weak, 0.25, axis=1),
                    (weak > 0.055).mean(1),
                    difference.mean(1),
                )
            )
        for seam in self.seams:
            v = sample(seam, loc)
            results.extend((v.mean(1), np.quantile(v, 0.18, axis=1)))
        return np.column_stack(results)

    def paths(self):
        # Extract continuous straight responses from the learned runoff map; padding keeps footprint edges quiet.
        mask = cv2.erode(self.mask.astype("u1"), np.ones((3, 3), np.uint8))
        heat = np.clip(self.seams[0] * 255, 0, 255).astype("u1") * mask
        if heat.max() < 36:
            return
        paths = []
        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        for floor in (max(30, heat.max() * 0.28), max(55, heat.max() * 0.52)):
            layer = (heat >= floor).astype("u1")
            thin = np.zeros_like(layer)
            while layer.any():
                inner = cv2.erode(layer, cross, borderType=cv2.BORDER_CONSTANT, borderValue=0)
                thin |= layer - cv2.dilate(inner, cross)
                layer = inner
            traced = cv2.HoughLinesP(thin, 0.6, np.pi / 120, 4, minLineLength=3, maxLineGap=2)
            if traced is not None:
                paths.extend(traced.reshape(-1, 2, 2))
        if not paths:
            return
        paths = self.origin + np.asarray(paths) * self.scale
        pr = self.profiles(paths)
        score = pr[:, 0] + pr[:, 4] + 1.5 * pr[:, 12] - 0.5 * pr[:, 14]
        for i in np.argsort(-score, kind="stable")[:18]:
            yield paths[i], "opposing slopes"

    def face_edges(self, roof):
        """Trace straight shared edges of connected regions with different predicted slopes."""
        from shapely.geometry import Polygon

        values = np.moveaxis(self.slope, 0, 2)
        values = cv2.GaussianBlur(values, (3, 3), 0.58)
        pix = values[self.mask]
        if len(pix) < 24:
            return
        centres = [pix.mean(0)]
        distance = ((pix - centres[0]) ** 2).sum(1)
        # Farthest-first on quantised gradients retains small dormer faces.
        for _ in range(6):
            c = pix[distance.argmax()]
            if distance.max() < 0.13**2:
                break
            centres.append(c)
            distance = np.minimum(distance, ((pix - c) ** 2).sum(1))
        centres = np.asarray(centres)
        for _ in range(5):
            labels = ((pix[:, None] - centres) ** 2).sum(2).argmin(1)
            for i in range(len(centres)):
                if np.any(labels == i):
                    centres[i] = pix[labels == i].mean(0)
        regions = np.zeros(self.mask.shape, np.uint8)
        regions[self.mask] = labels + 1
        shapes = []
        for i in range(1, len(centres) + 1):
            contours, _ = cv2.findContours(
                (regions == i).astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for contour in contours:
                if cv2.contourArea(contour) < 8:
                    continue
                ring = cv2.approxPolyDP(contour, 0.85, True).reshape(-1, 2)
                if len(ring) < 3:
                    continue
                poly = Polygon(self.origin + self.scale * ring)
                if not poly.is_valid:
                    continue
                clipped = roof.intersection(poly)
                for face in getattr(clipped, "geoms", [clipped]):
                    if face.geom_type != "Polygon" or face.area * self.g**2 < 0.9:
                        continue
                    contour_pts = np.asarray(face.exterior.coords[:-1])
                    for j in range(len(contour_pts)):
                        loop = np.roll(contour_pts, -j, axis=0)
                        line = loop[:2]
                        d = line[1] - line[0]
                        size = np.linalg.norm(d)
                        if not 1.15 < size * self.g < 22:
                            continue
                        n = d[::-1] * [-1, 1] / size
                        mid = (line.mean(0) - self.origin) / self.scale
                        probes = np.rint([mid + n * 1.6, mid - n * 1.6]).astype(int)
                        if (probes < 0).any() or (probes >= len(regions)).any():
                            continue
                        a, b = regions[probes[:, 1], probes[:, 0]]
                        if not a or not b or a == b:
                            continue
                        shapes.append((line, loop))
        if not shapes:
            return
        profiles = self.profiles(np.array([p for p, _ in shapes]))
        # A change in the slope across the seam is useful even if both sides have
        # an along-seam gradient or one plane is close to flat.
        score = profiles[:, 3] + profiles[:, 7] + 1.2 * profiles[:, 12] - 0.50 * profiles[:, 14]
        for i in np.argsort(-score, kind="stable")[:24]:
            yield shapes[i]
