"""One eave at a time. Slide its two corners on the visible returns to keep the remaining structure fixed."""

import cv2
import numpy as np
from shapely import Polygon

from ..level_contours import spans
from ..roof_corner_anchors import sample

STEPS = np.arange(-28, 29) * 0.10


def move(p, g, i, metres, lines=None):
    a, t, n, d = spans(p) if lines is None else lines
    j = (i + 1) % len(d)
    h = metres / g
    u = t[i - 1] @ n[i]
    v = t[j] @ n[i]
    if min(abs(u), abs(v)) < 0.65 or d[i - 1] + h / u < 0.35 / g or d[j] - h / v < 0.35 / g:
        return None
    points = a.copy()
    points[i] += t[i - 1] * (h / u)
    points[j] += t[j] * (h / v)
    if (points[j] - points[i]) @ t[i] < 1.25 / g:
        return None
    q = Polygon(points, p.interiors)
    if q.is_valid and abs(q.area - p.area) < p.area * 0.36:
        return q


def signals(scene, field):
    # Seven channels include the colour aerial at native resolution.
    return np.concatenate((scene.im.astype("f") / 255, field[0][:, :, :4]), axis=2)


def features(bank, p, g, only=None):
    a, t, n, d = spans(p)
    index = np.flatnonzero(d * g >= 1.85) if only is None else np.array(only)
    if not len(index):
        return
    a = a[index]
    q = (
        a[:, None, None, :]
        + t[index, None, None, :]
        * (d[index, None, None, None] * np.linspace(0.06, 0.94, 15)[None, None, :, None])
        + n[index, None, None, :] * (STEPS / g)[None, :, None, None]
    )
    im = sample(bank, q)
    # Compare opposing sides and measure transition strength and continuity along the eave.
    left = (im[:, :-8] + im[:, 1:-7] + im[:, 2:-6]) / 3.0
    right = (im[:, 8:] + im[:, 7:-1] + im[:, 6:-2]) / 3.0
    dy = left - right
    edge = np.abs(dy[:, :, :, :3]).mean(-1)
    roof = dy[:, :, :, 3]
    other = right[:, :, :, 4]
    pooling = np.stack(
        (
            edge,
            roof,
            other,
            dy[:, :, :, 5],
            left[:, :, :, 3],
            right[:, :, :, 3],
            im[:, 4:-4, :, 6],
            left[:, :, :, :3].mean(-1),
            right[:, :, :, :3].mean(-1),
            edge > 0.08,
            roof > 0.38,
        ),
        -1,
    )
    centre = pooling.mean(2)
    x = np.concatenate(
        (centre, pooling[:, :, :4].mean(2), pooling[:, :, -4:].mean(2), pooling.std(2)), axis=-1
    )
    cost = (
        centre[:, :, 0] + 0.25 * centre[:, :, 1] + 0.035 * centre[:, :, 9] + 0.07 * centre[:, :, 3]
    )
    for row, i in enumerate(index):
        z = x[row]
        for sign in (-1, 1):
            choices = []
            for score in (cost[row], centre[row, :, 1], centre[row, :, 0]):
                for k in np.argsort(-score):
                    if (k - 24) * sign < 3 or any(abs(k - c) < 4 for c in choices):
                        continue
                    if score[k] > 0.045:
                        choices.append(int(k))
                    break
            for k in choices:
                h = (k - 24) * 0.1
                f = np.r_[
                    h,
                    abs(h),
                    d[i] * g,
                    cost[row, k],
                    cost[row, 24],
                    cost[row, k] - cost[row, 24],
                    z[k],
                    z[24],
                    z[k] - z[24],
                    z[min(k, 24) : max(k, 24) + 1].mean(0),
                ]
                yield int(i), h, f.tolist()


def proposed(scene, p, g, field):
    lines = spans(p)
    for i, h, x in features(signals(scene, field), p, g):
        q = move(p, g, i, h, lines)
        if q is None:
            continue
        a, b, c, d = q.bounds
        if a < 0 or b < 0 or c >= scene.im.shape[1] or d >= scene.im.shape[0]:
            continue
        yield q, x


def collect(rows, rng):
    from . import data_level_contours as d

    previous = None
    for r in rows:
        if previous != r["sha"]:
            previous = r["sha"]
            scene = d.scene(r["photo"], previous, r["id"].startswith("prior-"))
        y = Polygon(*r["full"])
        g = r["g"]
        lines = spans(y)
        bank = signals(scene, scene.field(y))
        # Intact returns provide negative proposals on every roof.
        intact = [dict(x=f, good=False, bad=True) for i, h, f in features(bank, y, g)]
        yield dict(id=r["id"], task="intact", proposals=intact)
        for i in np.flatnonzero(lines[3] * g > 2.2):
            for sign in (-1, 1):
                amount = float(sign * rng.uniform(0.45, 2.5))
                p = move(y, g, i, amount, lines)
                if p is None:
                    continue
                proposals = []
                for _, h, f in features(signals(scene, scene.field(p)), p, g, [i]):
                    err = abs(amount + h)
                    proposals.append(
                        dict(
                            x=f,
                            good=err < 0.28 and err < abs(amount) * 0.5,
                            bad=err >= abs(amount) or abs(amount) < 0.65 * abs(h),
                        )
                    )
                yield dict(id=r["id"], task="out" if sign > 0 else "in", proposals=proposals)


def main():
    from . import data_level_contours as d
    from .reserve_level_contours import WORK, digest, seal

    cv2.setNumThreads(1)
    data = {}
    for idx, role in enumerate(["train", "calibration"]):
        data[role] = list(collect(d.development(role), np.random.default_rng(91230 + idx)))
        print(
            role,
            len(data[role]),
            sum(len(r["proposals"]) for r in data[role]),
            sum(any(q["good"] for q in r["proposals"]) for r in data[role]),
        )
    seal(WORK / "slides.json", dict(**data, source=digest(__file__)))


if __name__ == "__main__":
    main()
