"""Compare connected roof shapes with a learned aerial map of ridges, hips and valleys."""

from functools import lru_cache

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.special import expit

from . import roof_shape_candidates as shapes
from .direct_valleys import REGISTRATION, roof_chip
from .measured_valley_branches import sample
from .roof_fold_evidence import KINDS

IMAGE = REGISTRATION.with_name("roof-shapes-v47.onnx")
RANK = IMAGE.with_name("roof-shapes-v47-optical.npz")


@lru_cache(maxsize=2)
def session(digest):
    import onnxruntime as ort

    from .roof_fold_release import DIGEST

    if DIGEST(IMAGE) != digest:
        raise ValueError("Aerial roof map changed")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(IMAGE), sess_options=opts, providers=["CPUExecutionProvider"])


class Field:
    def __init__(self, image, roof, g, digest):
        chip, self.origin, self.step = roof_chip(image, roof, g)
        self.mask = chip[..., 3] > 127
        runs = []
        forms = []
        for flipx, flipy in ((False, False), (True, False), (False, True), (True, True)):
            sx = -1 if flipx else 1
            sy = -1 if flipy else 1
            inp = np.ascontiguousarray(chip[::sy, ::sx].transpose(2, 0, 1)[None], dtype="f4") / 255
            logits, form = session(digest).run(None, {"roof": inp})
            runs.append(expit(logits[0, :, ::sy, ::sx]))
            forms.append(expit(form[0]))
        self.maps = np.mean(runs, axis=0) * self.mask
        self.form = np.mean(forms, axis=0)
        self.mass = (self.maps**3).sum((1, 2))

    def features(self, graph):
        values = []
        for j, kind in enumerate(KINDS):
            lines = [q["points"] for q in graph["lines"] if q["kind"] == kind]
            if not lines:
                values.extend([0.0] * 6)
                continue
            pix = np.rint((np.asarray(lines) - self.origin) * 16 / self.step).astype("i4")
            canvas = np.zeros(self.mask.shape, np.uint8)
            for a, b in pix:
                cv2.line(canvas, tuple(a), tuple(b), 255, 1, cv2.LINE_AA, 4)
            mark = canvas > 45
            if not mark.any():
                values.extend([0.0] * 6)
                continue
            dist = distance_transform_edt(~mark)
            confidence = self.maps[j, mark]
            recall = np.sum(self.maps[j] ** 3 * np.exp(-0.5 * (dist / 1.9) ** 2)) / max(
                1e-4, self.mass[j]
            )
            values.extend(
                [
                    len(lines),
                    mark.sum() ** 0.5,
                    confidence.mean(),
                    np.quantile(confidence, 0.2),
                    confidence.max(),
                    recall,
                ]
            )
        return np.array(values)

    def gables(self, roof, g):
        rect = np.asarray(roof.minimum_rotated_rectangle.exterior.coords[:4])
        v = rect[[1, 3]] - rect[0]
        if roof.area / (np.prod(np.linalg.norm(v, axis=1))) < 0.62:
            return []
        out = []
        mids, tilts = np.meshgrid(np.linspace(0.22, 0.78, 27), np.linspace(-0.19, 0.19, 7))
        mids, tilts = mids.ravel(), tilts.ravel()
        xx = np.linspace(0.04, 0.96, 31)
        x = np.broadcast_to(xx, (len(mids), len(xx)))
        y = mids[:, None] + tilts[:, None] * (x - 0.5)
        for axes in (v, v[::-1]):
            span, width = np.linalg.norm(axes, axis=1) * g
            if min(span, width) < 2.4 or span / width < 0.6:
                continue
            frame = shapes.Frame(rect[0], axes)
            loc = (frame.world(np.stack([x, y], axis=-1)) - self.origin) / self.step
            scores = sample(self.maps[0], loc)
            norm = axes[1] / np.linalg.norm(axes[1])
            delta = norm * min(1.20, 0.15 * width) / (g * self.step)
            control = (sample(self.maps[0], loc + delta) + sample(self.maps[0], loc - delta)) / 2
            merit = (
                scores.mean(1)
                + 0.35 * np.quantile(scores, 0.25, axis=1)
                + 0.33 * (scores - control).mean(1)
            )
            placed = []
            for idx in np.argsort(-merit, kind="stable"):
                if any(
                    (abs(mids[idx] - mids[k]) + 0.4 * abs(tilts[idx] - tilts[k])) * width < 0.35
                    for k in placed
                ):
                    continue
                gr = shapes.draw(roof, g, frame, (mids[idx], tilts[idx], 0.0, 0.0), 0)
                if gr is None:
                    continue
                placed.append(idx)
                out.append(("mapped-crest", gr))
                if len(placed) >= 2:
                    break
        return out


def group(graph):
    kinds = {q["kind"] for q in graph["lines"]}
    if not kinds:
        return "single-plane"
    if "valley" in kinds:
        return "valley"
    if "hip" in kinds:
        return "hip"
    return "ridge"


def feature_options(image, roof, g, base, options, image_hash):
    if not shapes.available(base) or not 16 < roof.area * g * g < 1300:
        return []
    field = Field(image, roof, g, image_hash)
    original = field.features(base)
    rect = roof.minimum_rotated_rectangle
    widths = np.linalg.norm(np.diff(np.asarray(rect.exterior.coords), axis=0), axis=1) * g
    context = [
        roof.area / rect.area,
        min(widths),
        max(widths),
        len(roof.simplify(0.22 / g).exterior.coords),
        len(base["roofFaces"]),
        len(base["lines"]),
    ]
    before = len(base["lines"])
    provenance = (*shapes.FAMILIES, "mapped-crest")
    seen = set()
    result = []
    for family, graph in [*((name, gr) for name, gr, _ in options), *field.gables(roof, g)]:
        key = tuple(
            sorted(
                (q["kind"], *sorted(tuple(p) for p in np.round(q["points"], 4)))
                for q in graph["lines"]
            )
        )
        if key in seen:
            continue
        seen.add(key)
        desc = field.features(graph)
        # The source of the fit is separate from its observed ridge/hip/valley content.
        x = np.r_[
            context,
            field.form,
            np.log1p(field.mass),
            np.eye(len(provenance))[provenance.index(family)],
            desc,
            original,
            desc - original,
        ]
        category = group(graph) + ("-blank" if before == 0 else "-drawn")
        result.append((category, graph, x))
    return result
