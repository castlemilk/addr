"""Fit examples contain intact roofs, almost-square eaves and individual small surfaces."""

import hashlib
from collections import Counter
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from shapely import Polygon
from shapely.affinity import translate

from .. import eave_context as geom
from . import embed_eave_context as emb
from . import offer_eave_context as offer
from . import parts_eave_bearings as occluded
from . import samples_eave_pivots as pivot
from . import train_eave_pivots as first
from .reserve_eave_context import ACTUAL, DEV, OUT, WORK, files, read, seal, verify
from .samples_run_offsets import scores

BANK = WORK / "development.pkl"
MANIFEST = OUT / "examples.json"


def disturb(y, g, key):
    """Alter map geometry, never imagery. Apply the same camera error to target and input."""
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:12], 16))
    v, t, n, d = geom.spans(y)
    offset = np.clip(rng.normal(0, 0.63, 2), -1.6, 1.6) / g
    yield "intact", y, y
    yield "registration", translate(y, *offset), translate(y, *offset)
    for kind, p in pivot.damaged(y, g, key):
        if kind in ["tilt", "step", "cut"]:
            yield kind, translate(p, *offset), translate(y, *offset)
    # Over-regularising a real end can leave a nearly rectangular input.
    for i in np.argsort(-d)[:2]:
        j = (i + 1) % len(v)
        change = rng.choice([-1, 1]) * rng.uniform(0.45, 1.23)
        a = int(np.argmax(abs(t[i])))
        z = v.copy()
        fraction = rng.choice([0.0, 0.18, 0.8, 1.0])
        z[[i, j], 1 - a] += np.array([fraction, fraction - 1]) * change / g
        q = Polygon(z, y.interiors)
        if q.is_valid and 0.7 < q.area / y.area < 1.32:
            yield "end", translate(q, *offset), translate(y, *offset)
    # Random, non-uniformly spaced step erosion along a single eave.
    if len(v) == 4:
        for kind, p in occluded.interrupted(y, g, key):
            yield kind, translate(p, *offset), translate(y, *offset)
        for i in np.argsort(-d)[:2]:
            a, b, c, e = np.roll(v, -i, 0)
            f = np.linspace(0, 1, 13)
            dents = np.exp(-(((f - rng.uniform(0.18, 0.65)) / 0.29) ** 2)) * rng.uniform(0.24, 0.47)
            jitter = rng.normal(0, 0.05, (len(f), 2)) / g
            q = Polygon(
                np.vstack([a + (b - a) * f[:, None] + (e - a) * dents[:, None] + jitter, c, e])
            )
            if q.is_valid:
                yield "canopy", translate(q, *offset), translate(y, *offset)


def examples(r):
    p = Polygon(*r["primary"])
    q = Polygon(*r["full"])
    g = r["g"]
    yield "primary", p
    if q.area - p.area > 45:
        yield "union", q
    for j, part in enumerate(r["parts"][1:]):
        if isinstance(part, list) and len(part) == 4:
            y = Polygon(part)
            if y.area * g * g >= 4:
                yield "small" + str(j), y


def options(p, g, view):
    raw = list(geom.proposed(p, g, view))
    # Sample the free-pivot grid uniformly, independently of the desired outcome.
    subset = [o for o in raw if o[0] == "free"]
    step = max(1, int(np.ceil(len(subset) / 32)))
    return [o for o in raw if o[0] != "free"] + subset[::step]


def rows(r, net, actual):
    g = r["g"]
    sc = emb.scene(r)
    for scope, z in examples(r):
        for mode, p, y in disturb(z, g, r["id"] + scope):
            if (
                mode in ("step", "tilt", "cut", "end")
                and len(geom.spans(z)[0]) == 4
                and scope.startswith("small")
            ):
                continue
            yield from record(sc, r, net, p, y, g, scope, mode)
    for a in actual:
        if a["id"] == r["id"]:
            yield from record(
                sc, r, net, Polygon(*a["start"]), Polygon(*a["truth"]), g, a["mode"], "native"
            )


def record(sc, r, net, p, y, g, scope, mode):
    if not p.is_valid:
        return
    # Keep the complete encoder window and the registration search band.
    x0, t, h, b = p.bounds
    size = max(100, round(max(h - x0, b - t) * 1.32 + 36)) + 8
    left = int(max(0, (x0 + h - size) / 2))
    top = int(max(0, (t + b - size) / 2))
    crop = (slice(top, top + size), slice(left, left + size))
    sc = SimpleNamespace(
        im=sc.im[crop],
        cache={k: v[(slice(None), *crop)] if k.startswith("p") else v for k, v in sc.cache.items()},
    )
    p = translate(p, -left, -top)
    y = translate(y, -left, -top)
    view = geom.register(sc, p, g)
    os = options(p, g, view)
    if not os:
        return
    layers = emb.maps(net, sc, p)
    names, x = offer.matrix(geom.describe(p, [q for _, q in os], g, view, layers))
    yield dict(
        id=r["id"],
        mode=mode,
        scope=scope,
        base=scores(p, p, y, g),
        names=names,
        x=x,
        kind=[k for k, q in os],
        ys=[scores(p, q, y, g) for _, q in os],
        err=view.detail,
    )


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    verify()
    dev = read(DEV)
    folds = read(first.META)["folds"]
    actual = [a for a in read(ACTUAL)["rows"] if a["role"] in dev]
    output = {role: [] for role in dev}
    for i in [3, 0, 1, 2]:
        import time

        for _ in range(360):
            if all(emb.weights(k, i).exists() for k in emb.HEADS):
                break
            time.sleep(2)
        nets = emb.load(i)
        role = "calibration" if i == 3 else "train"
        for r in dev[role]:
            if i != 3 and folds[r["sha"]] != i:
                continue
            output[role].extend(rows(r, nets, actual))
            print(i, r["id"], len(output[role]))
    offer.save(BANK, output)
    stats = {
        k: dict(
            roofs=len({t["id"] for t in group}),
            modes=dict(Counter(t["mode"] for t in group)),
            offers=sum(len(t["ys"]) for t in group),
        )
        for k, group in output.items()
    }
    seal(
        MANIFEST,
        dict(
            stats=stats,
            files=files(
                __file__,
                DEV,
                BANK,
                ACTUAL,
                emb.RECORD,
                geom.__file__,
                offer.__file__,
                emb.__file__,
                pivot.__file__,
                occluded.__file__,
            ),
        ),
    )
    print(stats)


if __name__ == "__main__":
    main()
