"""Decode undirected roof lines and their two endpoints from a single aerial crop."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.special import expit

from .direct_valleys import roof_chip
from .measured_valley_branches import sample
from .roof_fold_release import DIGEST
from .roof_shape_image import IMAGE as BASE_IMAGE

IMAGE = BASE_IMAGE.with_name("aerial-valley-axes-v49.onnx")
SCALE = 12.0


@lru_cache(maxsize=2)
def session(digest):
    import onnxruntime as ort

    if DIGEST(IMAGE) != digest:
        raise ValueError("Changed aerial endpoint weights")
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    o.inter_op_num_threads = 1
    return ort.InferenceSession(str(IMAGE), sess_options=o, providers=["CPUExecutionProvider"])


class Field:
    def __init__(self, photo, roof, g):
        chip, self.origin, self.step = roof_chip(photo, roof, g)
        self.mask = chip[::2, ::2, 3] > 0
        z = np.ascontiguousarray(chip.transpose(2, 0, 1)[None], dtype="f4") / 255.0
        out, form = session(DIGEST(IMAGE)).run(None, {"roof": z})
        self.out = out[0]
        self.maps = expit(self.out[:4]) * self.mask
        self.form = expit(form[0])

    def lines(self, role, limit):
        heat = self.maps[role]
        maxima = (heat == maximum_filter(heat, size=5)) & (heat > 0.055)
        yy, xx = np.nonzero(maxima)
        ranked = np.argsort(-heat[yy, xx], kind="stable")[:limit]
        for i in ranked:
            x, y = xx[i], yy[i]
            offset = self.out[4 + role * 4 : 6 + role * 4, y, x].clip(-1, 1)
            v = self.out[6 + role * 4 : 8 + role * 4, y, x] * SCALE
            middle = np.array([x, y]) + offset
            path = self.origin + self.step * 2 * np.array([middle - v, middle + v])
            yield path, float(heat[y, x])

    def proposals(self, g, native):
        """Optimise direction against the learned trough response, with native seam alternatives."""
        angles = np.deg2rad([-32.0, -16.0, 0.0, 16.0, 32.0])
        tt = np.linspace(0.04, 0.96, 15)
        for line, _ in self.lines(0, 12):
            delta = line[1] - line[0]
            length = np.linalg.norm(delta)
            if not 0.85 < length * g < 30:
                continue
            u = delta / length
            yield line, "endpoint"
            centre = line.mean(0)
            n = u[::-1] * [-1, 1]
            dirs = u * np.cos(angles[:, None]) + n * np.sin(angles[:, None])
            variants = [
                np.array(
                    [
                        centre + s * n / g - v * length * f * 0.5,
                        centre + s * n / g + v * length * f * 0.5,
                    ]
                )
                for v in dirs
                for s in (-0.36, 0.0, 0.36)
                for f in (0.80, 1.0, 1.30)
            ]
            for seg in native:
                d = seg[1] - seg[0]
                size = np.linalg.norm(d)
                v = d / max(size, 1e-6)
                if abs(v @ u) < 0.78 or min(size, length) * g < 1.1:
                    continue
                t = (centre - seg[0]) @ v
                closest = seg[0] + t * v
                if -0.4 / g < t < size + 0.4 / g and np.linalg.norm(closest - centre) * g < 0.82:
                    variants.extend(
                        (seg, np.array([closest - v * length * 0.5, closest + v * length * 0.5]))
                    )
            paths = np.array(variants)
            d = paths[:, 1] - paths[:, 0]
            ns = d[:, ::-1] * [-1, 1] / np.linalg.norm(d, axis=1)[:, None].clip(0.001)
            loc = (paths[:, :1] + tt[None, :, None] * d[:, None, :] - self.origin) / (self.step * 2)
            shift = ns[:, None, :] * 0.59 / (g * self.step * 2)
            support = sample(self.maps[2], loc)
            outer = (sample(self.maps[2], loc + shift) + sample(self.maps[2], loc - shift)) / 2
            weight = (
                support.mean(1)
                + 0.52 * (support - outer).mean(1)
                + 0.30 * np.quantile(support, 0.2, axis=1)
            )
            selected = []
            for j in np.argsort(-weight, kind="stable"):
                if any(
                    min(
                        np.linalg.norm(paths[j] - v, axis=1).max(),
                        np.linalg.norm(paths[j] - v[::-1], axis=1).max(),
                    )
                    * g
                    < 0.42
                    for v in selected
                ):
                    continue
                selected.append(paths[j])
                yield paths[j], "mapped seam"
                if len(selected) == 2:
                    break
