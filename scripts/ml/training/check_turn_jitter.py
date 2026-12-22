"""Stress the two step estimators with slightly tilted baseline edges.

Identical photographs and survey targets. Only the straight replacement
for a staircase moves. Do not tune thresholds on these repeat observations.
"""

from pathlib import Path

import cv2
import numpy as np
from shapely import from_wkt, set_precision
from shapely.geometry import Polygon

from ..roof_step_chain import frame
from .check_roof_turns import archive, infer
from .check_step_chain import measure, totals
from .check_wing_edges import attempts
from .replay_step_chain import infer as previous
from .train_roof_turns import OUT, PRIOR, digest, write


def variants():
    for row, _ in archive():
        if row["kind"] != "stairs":
            continue
        photo = Path(row["image"]["path"])
        if digest(photo) != row["image"]["sha256"]:
            raise ValueError("Changed aerial")
        rgb = cv2.imread(str(photo))[:, :, ::-1].copy()
        ref = from_wkt(row["reference"])
        g = row["g"]
        base = next(
            p for kind, i, p in attempts(ref, rgb, g, 0) if kind == "stairs" and i == row["vertex"]
        )
        pts = np.asarray(base.exterior.coords[:-1])
        _, basis = frame(pts, g)
        for sign in [-1, 1]:
            z = pts.copy()
            # Normal displacement 0.30 m at the centre with a small tilt.
            z[:2] += sign * np.array([[0.14], [0.46]]) * basis[1] / g
            shape = Polygon(z)
            if (
                not shape.is_valid
                or shape.area < ref.area * 0.60
                or ref.difference(shape).area * g * g < 0.01
            ):
                continue
            yield (row["id"], row["vertex"], sign), (shape, rgb, g, ref)


def run():
    data = dict(variants())
    first = dict(previous((k, (p, rgb, g, (), None)) for k, (p, rgb, g, _) in data.items()))

    def stream():
        for k, (p, rgb, g, _) in data.items():
            before, ev = first[k] or (None, None)
            if ev and (ev["route"] != "profile" or len(ev["height"]) <= 3):
                continue
            yield k, (p, rgb, g, before)

    second = dict(infer(stream()))
    rows = []
    for k, (p, _, g, ref) in data.items():
        old = first[k][0] if first[k] else p
        new, ev = second.get(k) or (old, None)

        def score(z, g=g, p=p, ref=ref):
            return measure(*[set_precision(poly, 0.0001 / g) for poly in (ref, p, z)], g)

        rows.append(
            dict(
                id=k[0],
                vertex=k[1],
                direction=k[2],
                before=score(old),
                after=score(new),
                evidence=ev,
                outlines=[list(z.exterior.coords) for z in (p, old, new)] if ev else None,
            )
        )
    stats = totals(rows)
    print(stats)
    write(
        OUT / "sensitivity.json",
        dict(
            totals=stats,
            trials=rows,
            source=digest(OUT / "model.json"),
            selector=digest(OUT / "selector.json"),
            baseline=digest(PRIOR / "challenge.json"),
        ),
    )


if __name__ == "__main__":
    run()
