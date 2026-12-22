"""Curved outline interruptions and setback counterexamples on the archived intact photos."""

import hashlib

import numpy as np
from shapely import Polygon

from ..eave_bearings import spans
from .data_level_contours import dump
from .reserve_eave_bearings import INPUT, WORK, parent, read, seal, verify

EXTRA = WORK / "curves.json"
GOLD = WORK / "curves-gold.json"


def challenge(p, g, key):
    rng = np.random.default_rng(int(hashlib.sha256((key + "curved").encode()).hexdigest()[:10], 16))
    v, t, n, d = spans(p)
    # Challenge generalisation to full contours with any number of wings.
    for i in np.argsort(-d):
        if d[i] * g < 2.4:
            continue
        a, b, *rest = np.roll(v, -i, axis=0)
        pos = rng.uniform(0.31, 0.65)
        width = min(0.285, pos - 0.04, 1 - pos - 0.04)
        depth = min(rng.uniform(0.81, 1.76) / g, 0.24 * d[i])
        x = np.linspace(pos - width, pos + width, 12)

        def draw(local, a=a, b=b, rest=rest):
            return Polygon(np.vstack([a, local, b, *rest]), p.interiors)

        y = depth * np.sin((x - x.min()) * np.pi / np.ptp(x)) ** 0.6
        z = a + x[:, None] * (b - a) - n[i] * y[:, None] + rng.normal(0, 0.048 / g, (len(x), 2))
        notch = (
            a
            + (b - a) * np.array([x[0], x[0], x[-1], x[-1]])[:, None]
            - n[i] * depth * np.array([0, 1, 1, 0])[:, None]
        )
        q, s = draw(z), draw(notch)
        if q.is_valid and s.is_valid and q.hausdorff_distance(p) * g > 0.35:
            yield "canopy", q, p
            yield "setback", s, s
            return


def main():
    verify()
    rows = read(INPUT)["rows"]
    roster = read(parent.base.WORK / "artificial-truth.json")
    extra, gold = {}, {}
    for k, z in roster.items():
        if z["mode"] != "intact":
            continue
        r = rows[k]
        assert r["start"] == z["target"]
        for mode, p, y in challenge(Polygon(*r["start"]), r["g"], k):
            j = f"curve{len(extra):04d}"
            extra[j] = dict(source=r["source"], g=r["g"], start=dump(p), peers=[])
            gold[j] = dict(group="curve_" + mode, truth=dump(y), title=r["source"] + " · " + mode)
    seal(EXTRA, extra)
    seal(GOLD, gold)
    print(len(extra), len({r["source"] for r in extra.values()}))


if __name__ == "__main__":
    main()
