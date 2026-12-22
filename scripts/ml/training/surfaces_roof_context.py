"""Train against two targets per roof, with independent main and full outlines.

A visible second surface can be useful for drafting even when extending the mapped roof is unsafe.
"""

import pickle

import numpy as np
from shapely import Polygon
from sklearn.ensemble import ExtraTreesRegressor

from . import train_roof_context as t
from .reserve_roof_context import OUT, ROOT, digest, parent, read, seal

MODEL = ROOT / "surfaces.pkl"
META = OUT / "surface-fit.json"


def targets(p, q, truth, g):
    a = q - p
    b = p - q
    n = truth.area
    off = (a - truth).area
    lost = b.intersection(truth).area
    return [
        t.geom.iou(q, truth) - t.geom.iou(p, truth),
        off / n,
        lost / n,
        float(off > 0.35 * a.area and a.area * g * g > 0.01),
        float(lost > 0.35 * b.area and b.area * g * g > 0.01),
    ]


def features(opt):
    x = opt["x"]
    return (
        x
        + [
            float(opt["src"] == v)
            for v in (
                "attach",
                "stack",
                "axes",
                "simplify",
                "rectangle",
                "detail",
                "common",
                "union",
                "cover",
            )
        ]
        + [min(x[i], x[j]) for i, j in [(0, 7), (5, 12), (34, 39), (36, 41)]]
    )


def choices(net, opts):
    if len(opts) == 1:
        return np.zeros(1), np.zeros(1), np.zeros((1, 10))
    y = np.vstack([np.zeros(10), net.predict([features(o) for o in opts[1:]])])
    # Predict risks in m² relative to the intended surface. Do not count an extra tile and an extra dwelling equally.
    main = y[:, 0] - 1.2 * y[:, 1] - y[:, 2]
    full = y[:, 5] - 0.8 * y[:, 6] - 0.7 * y[:, 7]
    return main, full, y


def select(opts, info, tol):
    main, full, y = info
    j = int(np.argmax(main))
    b = int(np.argmax(full))
    if not j:
        return j, b, 0, "no primary gain"
    x = opts[j]["x"]
    if main[j] < tol:
        return j, b, 0, "small gain"
    if x[29] > 0.005 and (min(x[5], x[12]) < 0.72 or x[23] > 0.45):
        return j, b, 0, "different surface"
    if x[30] > 0.005 and max(x[6], x[13]) > 0.28:
        return j, b, 0, "visible cut"
    if min(x[0], x[7]) < 0.72 or x[31] > 1.5:
        return j, b, 0, "ambiguous extent"
    if max(y[j, 3], y[j, 4]) > 0.28:
        return j, b, 0, "risk"
    return j, b, j, "primary fit"


def main():
    labels = {r["id"]: r for k in ("train", "calibration") for r in parent.development(k)}
    known = t.data()
    x = []
    y = []
    weights = []
    check = []
    for k, row in known.items():
        opts = row["options"]
        p = Polygon(*opts[0]["shape"])
        a = labels[k]
        g = a["g"]
        primary = Polygon(*a["primary"])
        complete = Polygon(*a["full"])
        if a["role"] == "calibration":
            check.append((opts, p, primary, complete, g))
            continue
        for opt in opts[1:]:
            q = Polygon(*opt["shape"])
            error = targets(p, q, primary, g) + targets(p, q, complete, g)
            x.append(features(opt))
            y.append(error)
            weights.append(
                (1 + min(4, 8 * max(abs(error[0]), abs(error[5]), error[1], error[6]))) / len(opts)
            )
    net = ExtraTreesRegressor(
        n_estimators=256, max_features=0.65, min_samples_leaf=4, random_state=71226, n_jobs=2
    )
    net.fit(x, y, sample_weight=weights)
    net.n_jobs = 1
    data = [(opts, choices(net, opts), p, u, v, g) for opts, p, u, v, g in check]

    def assess(tol, stage):
        active = []
        for opts, info, p, u, v, g in data:
            j = select(opts, info, tol)[stage]
            if j:
                q = Polygon(*opts[j]["shape"])
                active.append(targets(p, q, u if stage != 1 else v, g))
        return dict(
            t=tol,
            n=len(active),
            gain=sum(e[0] for e in active) / len(check),
            outside=sum(e[1] for e in active),
            errors=sum(bool(e[3] or e[4] or e[0] < 0) for e in active),
        )

    sweep = [assess(e, 2) for e in (0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 1.1)]
    best = max([a for a in sweep if not a["errors"]], key=lambda a: (a["gain"], -a["t"]))
    if not MODEL.exists():
        MODEL.write_bytes(pickle.dumps(net, protocol=5))
    if META.exists() and digest(MODEL) != read(META)["files"][str(MODEL)]:
        raise ValueError("changed weights")
    if not np.allclose(
        net.predict(x), pickle.loads(MODEL.read_bytes()).predict(x), atol=1e-10, rtol=0
    ):
        raise ValueError("reload")
    info = dict(
        examples=len(x),
        primary=assess(0, 0),
        full=assess(0, 1),
        calibration=sweep,
        selected=best,
        files={str(f): digest(f) for f in [__file__, t.RULES, t.DATA, MODEL, OUT / "surfaces.md"]},
    )
    seal(META, info)
    print(info["primary"], info["full"], best)


def reload():
    info = read(META)
    for k, d in info["files"].items():
        if digest(k) != d:
            raise ValueError(k)
    return pickle.loads(MODEL.read_bytes()), info["selected"]["t"]


if __name__ == "__main__":
    main()
