"""Rounded or stair-stepped corner loss in the roof mask. Never edits the source aerial."""

import numpy as np
from shapely import Polygon

from .. import canopy_spans as cs
from . import collect_canopy_spans as collect
from .data_level_contours import dump
from .reserve_canopy_spans import DEV, INPUT, OUT, SPLIT, WORK, files, read, seal, verify

CACHE = WORK / "rough.json"
LOCK = OUT / "rough-lock.json"


def bite(p, g, rng, kind):
    v, t, _, d = cs.spans(p)
    valid = [
        i
        for i in range(len(v))
        if cs.cross(t[i - 1], t[i]) > 0.88 and min(d[i - 1], d[i]) * g > 1.25
    ]
    if not valid:
        return
    i = rng.choice(valid)
    aa, bb = -t[i - 1], t[i]
    r = min(rng.uniform(0.72, 3.5), min(d[i - 1], d[i]) * g * 0.65) / g
    b = r * rng.uniform(0.7, 1.2)
    if kind == 0:
        theta = np.linspace(0, np.pi / 2, rng.integers(6, 10))
        scale = rng.uniform(0.81, 1.12, len(theta))
        arc = (r * aa * np.cos(theta)[:, None] + b * bb * np.sin(theta)[:, None]) * scale[:, None]
    else:
        x, y = np.linspace(1, 0, 5), np.linspace(0, 1, 5)
        arc = np.array(
            [aa * r * x[j] + bb * b * y[z] for j in range(4) for z in (j, j + 1)] + [bb * b]
        )
    pts = v[i] + arc
    pts[1:-1] = np.rint(pts[1:-1])
    q = Polygon(np.vstack([v[:i], pts, v[i + 1 :]]), p.interiors).simplify(0.3)
    if (
        not q.is_valid
        or q.geom_type != "Polygon"
        or (q - p).area * g * g > 0.01
        or (p - q).area * g * g < 0.3
    ):
        return
    return q, (v[i], r * g * 1.5)


def main():
    verify()
    packet = read(INPUT)
    split = read(SPLIT)["roles"]
    data = read(DEV)["rows"]
    rows = []
    rng = np.random.default_rng(13317)
    for n, (k, d) in enumerate(data.items()):
        assert split[k] in ("train", "calibration")
        field = collect.field(packet["photos"][k])
        g = d["g"]
        y = Polygon(*d["full"])
        for i in (0, 1):
            section = bite(y, g, rng, i)
            if not section:
                continue
            q, blind = section
            options = []
            for c in cs.generate(q, g):
                # Both the shape selector and routing check see the same potential repairs.
                a = cs.material(field, c, g, (0, 0), blind)
                extra = (c.added - y).area * g * g
                options.append(
                    dict(
                        kind=c.family,
                        geometry=c.geometry,
                        appearance=a,
                        shape=dump(c.shape),
                        error=c.shape.hausdorff_distance(y) * g,
                        precision=1 - extra / (c.added.area * g * g),
                        outside=extra,
                        veto="image limit" if a["clipped"] else "",
                    )
                )
            rows.append(
                dict(
                    key=k,
                    role=split[k],
                    mode="rough" + str(i),
                    g=g,
                    options=options,
                    initial=q.hausdorff_distance(y) * g,
                    start=dump(q),
                    truth=dump(y),
                )
            )
        if n % 20 == 0:
            print(n, len(rows))
    seal(CACHE, rows)
    seal(
        LOCK,
        dict(
            files=files(
                __file__,
                cs.__file__,
                collect.__file__,
                INPUT,
                DEV,
                SPLIT,
                OUT / "obstruction.md",
                CACHE,
            )
        ),
    )
    print(len(rows), sum(len(r["options"]) for r in rows))


if __name__ == "__main__":
    main()
