"""Follow a continuous photographed crease between opposing eaves at the native resolution."""

import cv2
import numpy as np
from shapely.affinity import scale
from shapely.geometry import Polygon

from . import roof_wing_axes as wings
from .direct_valley_inference import sample


class Transects:
    def __init__(self, im, roof, g):
        self.g = g
        self.origin = np.floor(roof.bounds[:2]).astype(int) - 5
        end = np.ceil(roof.bounds[2:]).astype(int) + 6
        raw = np.asarray(im.crop((*self.origin, *end)).convert("L"), np.float32)
        self.gray = cv2.GaussianBlur(raw, (0, 0), max(0.50, 0.12 / g))

    def align(self, line, roof, width):
        # The independent fit below handles both ends of each original axis.
        return None

    def trace(self, axis, roof):
        a, b = axis.line
        v = b - a
        length = np.linalg.norm(v)
        u = v / length
        n = np.array([-u[1], u[0]])
        t = np.linspace(0.07, 0.93, 31)
        xy = a + t[:, None] * v
        spread = min(1.1, 0.19 * axis.width)
        offsets = np.linspace(-spread, spread, 19)
        band = np.array([-0.95, -0.58, -0.32, -0.16, 0, 0.16, 0.32, 0.58, 0.95])
        loc = xy[:, None, None] + (offsets[:, None] + band[None, :])[None, :, :, None] * n
        val = sample(self.gray, loc / self.g - self.origin)
        side = val[..., 7] - val[..., 1]
        grad = val[..., 5] - val[..., 3]
        cap = val[..., 4] - (val[..., 2] + val[..., 6]) * 0.5
        floor = 4 + np.median(
            (abs(val[..., 0] - val[..., 1]) + abs(val[..., 7] - val[..., 8])) * 0.5
        )
        # Each end can move independently. Tile shadows and skylights affect
        # only part of a crease; test sign and persistence along both halves.
        d0, d1 = np.meshgrid(offsets, offsets)
        start, finish = d0.ravel(), d1.ravel()
        z = (start[:, None] * (1 - t) + finish[:, None] * t + spread) * 18 / (2 * spread)
        i = np.floor(z).astype(int).clip(0, 17)
        mix = z - i
        station = np.arange(len(t))

        def take(field):
            return ((1 - mix) * field[station, i] + mix * field[station, i + 1]) / floor

        step, edge, stripe = (take(field) for field in (side, grad, cap))

        def both(a):
            return np.minimum(abs(np.median(a[:, :15], axis=1)), abs(np.median(a[:, 16:], axis=1)))

        sign = np.maximum((step > 0).mean(1), (step < 0).mean(1))
        flank = abs(np.median(step, axis=1))
        acuity = abs(np.median(edge, axis=1))
        capping = abs(np.median(stripe, axis=1))
        # Locate the centre of the transition using its sharp core as well as
        # the broad difference between the two roof planes.
        objective = (
            0.35 * np.log1p(flank)
            + 1.15 * np.log1p(acuity)
            + 0.72 * np.log1p(capping)
            + 0.67 * np.log1p(both(edge))
            + 0.26 * sign
            - 0.18 * (abs(start) + abs(finish)) / (2 * spread)
        )
        half_edge = both(edge)
        half_step = both(step)
        half_cap = both(stripe)
        # A wide ridge cap has two margins; a single maximum can follow either
        # one. Sample the near-optimal band at each gable and let development
        # roofs teach which interpretation agrees with measured crests.
        margin = min(0.55, max(0.25, 2.5 * self.g))
        best = int(np.argmax(objective))
        indices = [best, int(np.argmax(half_step)), int(np.argmax(half_cap))]
        for ds, de in ((-1, -1), (1, 1), (-1, 1), (1, -1)):
            difference = np.hypot(
                start - start[best] - ds * margin, finish - finish[best] - de * margin
            )
            indices.append(int(np.argmax(objective - 1.8 * difference / margin)))
        for j in dict.fromkeys(indices):
            points = np.array([a + n * start[j], b + n * finish[j]])
            direction = wings.unit(points[1] - points[0])
            p = wings.span(roof, points.mean(0), direction)
            if p is None or not 0.78 <= np.linalg.norm(p[1] - p[0]) / length <= 1.24:
                continue
            features = [
                length,
                axis.width,
                axis.paired,
                axis.paired / length,
                length / axis.width,
                axis.parallel,
                flank[j],
                acuity[j],
                capping[j],
                half_step[j],
                half_edge[j],
                half_cap[j],
                sign[j],
                objective[j],
                floor,
                abs(start[j]) + abs(finish[j]),
                abs(start[j] - finish[j]),
                np.ptp(objective),
                np.sqrt(roof.area),
                objective[best] - objective[j],
                start[j] * np.sign(step[j].mean()),
                finish[j] * np.sign(step[j].mean()),
                np.quantile(abs(edge[j]), 0.20),
                np.quantile(abs(step[j]), 0.20),
            ]
            yield p, features


def candidates(im, roof, g, base):
    if (
        not isinstance(roof, Polygon)
        or not roof.is_valid
        or not 0.035 <= g <= 0.60
        or roof.area * g * g < 12
    ):
        return []
    surface = scale(roof, xfact=g, yfact=g, origin=(0, 0))
    photo = Transects(im, roof, g)
    existing = np.asarray([r["points"] for r in base["lines"]]).reshape(-1, 2, 2) * g
    result = []
    for axis in wings.axes_for(surface, photo):
        length = np.linalg.norm(axis.line[1] - axis.line[0])
        if length < 5 or length < 1.35 * axis.width or axis.paired < 0.25 * axis.width:
            continue
        for points, x in photo.trace(axis, surface):
            occupied = wings.parent.coincide(points, existing, 1)
            if not occupied:
                result.append(
                    dict(
                        points=(points / g).round(5).tolist(),
                        x=np.round(x, 5).tolist(),
                        occupied=False,
                    )
                )
    return result
