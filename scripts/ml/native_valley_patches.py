"""Classify a native image strip using its two roof surfaces and the roof's estimated light direction."""

from functools import lru_cache

import cv2
import numpy as np

from . import aerial_roof_slopes as slopes
from .direct_valleys import roof_chip
from .roof_channel_pixels import Crops

DIGEST = slopes.DIGEST
IMAGE = slopes.IMAGE.with_name("native-valley-patches-v49-1.onnx")


class Reader:
    def __init__(self, image, roof, g):
        self.crop = Crops(image, roof, g)
        self.g = g
        chip, _, _ = roof_chip(image, roof, g)
        field = slopes.Field(image, roof, g)
        mask = cv2.erode(field.mask.astype("u1"), np.ones((3, 3), "u1")).astype(bool)
        levels = (
            cv2.GaussianBlur(cv2.cvtColor(chip[:, :, :3], cv2.COLOR_RGB2GRAY), (5, 5), 1)[
                ::2, ::2
            ].astype(float)
            / 255
        )
        design = field.slope[:, mask].T
        self.light = np.zeros(2)
        self.fit = 0.0
        if len(design) >= 12:
            design = design - np.median(design, axis=0)
            response = levels[mask] - np.median(levels[mask])
            w = np.ones(len(response))
            for _ in range(3):
                aa = design.T * w
                coef = np.linalg.solve(
                    aa @ design + np.eye(2) * max(0.3, 0.012 * w.sum()), aa @ response
                )
                residual = response - design @ coef
                w = np.minimum(
                    1, max(0.025, np.median(abs(residual))) / np.maximum(abs(residual), 1e-8)
                )
            self.light = coef
            self.fit = np.sqrt(np.mean((design @ coef) ** 2)) / max(
                0.035, np.sqrt(np.mean(response**2))
            )
        self.field = field

    def inputs(self, paths):
        p = np.array(paths, dtype=float).reshape(-1, 2, 2).copy()
        if not len(p):
            return np.empty((0, 6, 40, 28), "u1"), np.empty((0, 12), "f4")
        d = p[:, 1] - p[:, 0]
        size = np.linalg.norm(d, axis=1)
        u = d / size[:, None].clip(1e-6)
        n = u[:, ::-1] * [-1, 1]
        light = self.light / max(np.linalg.norm(self.light), 0.035)
        flip = n @ light < 0
        p[flip] = p[flip, ::-1]
        u[flip] *= -1
        n[flip] *= -1
        chips = self.crop.patches(p)
        gray = cv2.cvtColor(chips[:, :, :, :3].reshape(-1, 28, 3), cv2.COLOR_RGB2GRAY).reshape(
            -1, 40, 28
        )
        mean = gray.reshape(len(p), -1).mean(1)
        std = gray.reshape(len(p), -1).std(1).clip(8)
        norm = np.clip(128 + (gray - mean[:, None, None]) * 42 / std[:, None, None], 0, 255).astype(
            "u1"
        )
        # Preserve the two narrow roof surfaces at original photo scale even on a large building.
        along = np.linspace(-0.14, 1.14, 40)
        xy = p[:, :1] + (p[:, 1:] - p[:, :1]) * along[None, :, None]
        xy = (
            xy[:, :, None]
            + n[:, None, None, :] * np.linspace(-1.5, 1.5, 28)[None, None, :, None] / self.g
            - self.crop.origin
        )
        native = []
        for b in np.array_split(xy, max(1, int(np.ceil(len(xy) / 64)))):
            img = cv2.remap(
                self.crop.rgb,
                b.astype("f4").reshape(-1, 28, 2),
                None,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            native.extend(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).reshape(-1, 40, 28))
        native = np.asarray(native, dtype="u1")
        features = self.field.profiles(p)
        context = np.column_stack(
            [
                n @ light,
                u @ light,
                np.full(len(p), np.linalg.norm(self.light)),
                np.full(len(p), self.fit),
                np.log1p(size * self.g) / 3,
                features[:, 3],
                features[:, 7],
                features[:, 11],
                features[:, 12],
                features[:, 14],
                mean / 255,
                std / 100,
            ]
        ).astype("f4")
        return np.ascontiguousarray(
            np.concatenate((chips, norm[:, :, :, None], native[:, :, :, None]), axis=3).transpose(
                0, 3, 1, 2
            )
        ), context


@lru_cache(maxsize=2)
def session(sha):
    import onnxruntime as ort

    if DIGEST(IMAGE) != sha:
        raise ValueError("Changed native valley patch weights")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    return ort.InferenceSession(str(IMAGE), opt, providers=["CPUExecutionProvider"])


def probabilities(x, context):
    parts = []
    for i in range(0, len(x), 96):
        z = np.ascontiguousarray(x[i : i + 96], dtype="f4") / 255
        c = context[i : i + 96]
        raw = session(DIGEST(IMAGE)).run(None, {"image": z, "light": c})[0]
        e = np.exp(raw - raw.max(1, keepdims=True))
        parts.append(e / e.sum(1, keepdims=True))
    return np.concatenate(parts) if parts else np.empty((0, 3))
