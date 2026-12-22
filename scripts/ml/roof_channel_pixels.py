"""Read an oriented colour crop around each full proposed branch at its native location."""

from functools import lru_cache

import cv2
import numpy as np

from . import roof_shape_model as baseline

IMAGE = baseline.CARD.with_name("roof-wing-channel-pixels-v48.onnx")


class Crops:
    def __init__(self, im, roof, g):
        lo = np.floor(np.array(roof.bounds[:2]) - 5 / g).astype(int)
        hi = np.ceil(np.array(roof.bounds[2:]) + 5 / g).astype(int)
        self.origin = lo
        self.g = g
        self.rgb = np.asarray(im.crop((*lo, *hi)).convert("RGB"))
        mask = np.zeros(self.rgb.shape[:2], np.uint8)
        for i, r in enumerate((roof.exterior, *roof.interiors)):
            cv2.fillPoly(
                mask,
                [np.rint((np.asarray(r.coords) - lo) * 16).astype(np.int32)],
                0 if i else 255,
                shift=4,
            )
        self.data = np.dstack([self.rgb, mask])

    def patches(self, paths):
        p = np.array(paths, dtype=float).reshape(-1, 2, 2)
        out = []
        for i in range(0, len(p), 96):
            q = p[i : i + 96]
            d = q[:, 1] - q[:, 0]
            lens = np.maximum(np.linalg.norm(d, axis=1), 1e-5)
            u = d / lens[:, None]
            # Context beyond both endpoints distinguishes through-lines from a terminating branch.
            extra = np.minimum(1.75 / self.g, 0.30 * lens)
            begin = q[:, 0] - extra[:, None] * u
            along = (lens + 2 * extra)[:, None] * np.linspace(0, 1, 40)[None, :]
            centre = begin[:, None, :] + along[:, :, None] * u[:, None, :]
            width = np.clip(lens * self.g * 0.33, 1.6, 3.5) / self.g
            offsets = width[:, None] * np.linspace(-1, 1, 28)[None, :]
            xy = (
                centre[:, :, None, :]
                + (u[:, ::-1] * [-1, 1])[:, None, None, :] * offsets[:, None, :, None]
                - self.origin
            )
            result = cv2.remap(
                self.data,
                xy.astype("f4").reshape(-1, 28, 2),
                None,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            out.append(result.reshape(-1, 40, 28, 4))
        return np.concatenate(out) if out else np.empty((0, 40, 28, 4), dtype="u1")


@lru_cache(maxsize=2)
def session(digest):
    import onnxruntime as ort

    if baseline.DIGEST(IMAGE) != digest:
        raise ValueError("Oriented pixel network changed")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(IMAGE), sess_options=options, providers=["CPUExecutionProvider"]
    )


def predict(patches, digest):
    if not len(patches):
        return np.empty((0, 3))
    net = session(digest)
    rows = []
    for i in range(0, len(patches), 96):
        x = patches[i : i + 96].transpose(0, 3, 1, 2).astype("f4") / 255
        # A channel's role is invariant to which end or which roof cheek is inspected first.
        flips = (x, x[:, :, ::-1, :], x[:, :, :, ::-1], x[:, :, ::-1, ::-1])
        batch = np.ascontiguousarray(np.concatenate(flips))
        logits = net.run(None, {"patch": batch})[0]
        logits -= logits.max(1, keepdims=True)
        prob = np.exp(logits)
        prob /= prob.sum(1, keepdims=True)
        rows.append(prob.reshape(4, len(x), 3).mean(0))
    return np.concatenate(rows)
