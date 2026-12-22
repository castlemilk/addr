"""Train a local corner alternative after the whole-frame calibration failed."""

import hashlib
import pickle
from collections import Counter

import cv2
import numpy as np
from shapely import Polygon
from shapely.affinity import translate
from sklearn.ensemble import ExtraTreesRegressor

from .. import occluded_quadrant as local
from . import collect_eave_bearings as coll
from . import parts_eave_bearings as levels
from . import train_eave_bearings as rule
from .data_level_contours import dump
from .offer_run_offsets import safety
from .reserve_eave_bearings import INPUT, OUT, ROOT, SPLIT, WORK, files, parent, read, seal, verify

MODEL = ROOT / "corners.pkl"
RULE = OUT / "corner-rule.json"
BANK = WORK / "corners.pkl"
LOCK = OUT / "corner-lock.json"


def simulated(p, g, key):
    # Multiple sampling densities. Occlusion and genuine recesses both have noisy vertices.
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:12], 16))
    v = local.spans(p)[0]
    for j in range(8):
        a, b, c, d = np.roll(v, -j % 4, axis=0)
        u = int(rng.integers(3, 9))

        def side(x, z, n):
            return np.linspace(x, z, n, endpoint=False)

        def rough(points, s):
            return points + rng.normal(0, s / g, points.shape)

        known = rough(np.vstack([side(b, c, u), side(c, d, u), [d]]), 0.056)
        edge = d + (a - d) * rng.uniform(0.23, 0.66)
        end = a + (b - a) * rng.uniform(0.22, 0.61)
        mid = edge + end - a
        for name, q in [
            ("broken", np.vstack([side(edge, end, 2 * u), [end]])),
            (
                "canopy",
                np.vstack(
                    [
                        side(edge, 0.5 * (edge + end) + rng.uniform(0.04, 0.32) * (mid - a), u),
                        side(0.5 * (edge + end) + 0.16 * (mid - a), end, u),
                        [end],
                    ]
                ),
            ),
            ("setback", np.vstack([side(edge, mid, u), side(mid, end, u), [end]])),
        ]:
            damaged = Polygon(np.vstack([known, rough(q, 0.058)]))
            y = Polygon([b, c, d, edge, mid, end]) if name == "setback" else p
            if damaged.is_valid and y.is_valid and damaged.area / p.area > 0.61:
                yield name, damaged, y


def samples(r, actual):
    g = r["g"]
    key = r["id"]
    for scope, y in coll.first.src.examples(r):
        yield "intact", y, y
        for mode, p in coll.errors.damaged(y, g, key + scope + "sides"):
            if mode in ("step", "cut", "missing", "extra"):
                yield mode, p, y
    for z in actual:
        if z["id"] == key:
            yield "native", Polygon(*z["start"]), Polygon(*z["truth"])
    # Older trace records carry a part count and geometry in primary/full.
    parts = r.get("parts", [])
    if parts and isinstance(parts[0], int):
        parts = [list(y.exterior.coords)[:-1] for _, y in coll.first.src.examples(r)]
    for j, v in enumerate(parts):
        if len(v) != 4:
            continue
        y = Polygon(v)
        for mode, p in levels.interrupted(y, g, key + "-" + str(j)):
            yield mode, p, y
        yield from simulated(y, g, key + "part" + str(j))


def develop():
    split = read(SPLIT)["roles"]
    folds = read(coll.first.META)["folds"]
    nets = [coll.first.load(j) for j in range(4)]
    actual = [
        r
        for r in read(parent.base.CACHE / "actual.json")["rows"]
        if split[r["id"]] in ("train", "calibration")
    ]
    by = {}
    for role in ("train", "calibration"):
        rows = []
        for r in coll.first.src.sources(role):
            assert role == split[r["id"]]
            frame = coll.first.src.photo(r)
            net = nets[3 if role == "calibration" else folds[r["sha"]]]
            for mode, p, y in samples(r, actual):
                g = r["g"]
                opts = local.options(p, frame, g, net)
                rows.append(
                    dict(
                        key=r["id"],
                        mode=mode,
                        base=coll.scores(p, p, y, g),
                        offers=[
                            dict(kind="corner", x=x, y=coll.scores(p, q, y, g)) for q, x in opts
                        ],
                    )
                )
        by[role] = rows
        print(role, len(rows), sum(len(r["offers"]) for r in rows))
    return by


def fit(rows, names):
    x = rule.vectors(rows, names)
    y = np.array([rule.targets(r, o) for r in rows for o in r["offers"]])
    w = np.array(
        [
            (3 if r["mode"] in ("intact", "native", "setback") else 1) / np.sqrt(len(r["offers"]))
            for r in rows
            for o in r["offers"]
        ]
    )
    return ExtraTreesRegressor(
        n_estimators=128,
        max_depth=14,
        min_samples_leaf=4,
        max_features=0.72,
        random_state=742,
        n_jobs=1,
    ).fit(x, y, sample_weight=w)


def rate(rows, names, model):
    options = [o for r in rows for o in r["offers"]]
    for o, (merit, risk) in zip(options, model.predict(rule.vectors(rows, names)), strict=True):
        o.update(score=round(float(merit - 0.58 * risk), 7), risk=round(float(risk), 7))


def main():
    verify()
    cv2.setNumThreads(1)
    dev = develop()
    names = sorted(next(o["x"] for z in dev["train"] for o in z["offers"]))
    model = fit(dev["train"], names)
    if not MODEL.exists():
        MODEL.write_bytes(pickle.dumps(model, protocol=5))
    check = pickle.loads(MODEL.read_bytes())
    cal = dev["calibration"]
    x = rule.vectors(cal, names)
    np.testing.assert_array_equal(check.predict(x), model.predict(x))
    rate(cal, names, model)
    val = rule.calibrate(cal, None)
    keyed = [
        (r["key"], r["mode"], len(r["offers"]))
        for r in cal
        if r["offers"] and r["offers"][rule.best(r)]["score"] >= val["threshold"]
    ]
    stat = {
        k: dict(
            total=len(v),
            sites=len(set(z["key"] for z in v)),
            modes=Counter(r["mode"] for r in v),
            options=sum(len(r["offers"]) for r in v),
        )
        for k, v in dev.items()
    }
    seal(
        RULE,
        dict(
            counts=stat,
            names=names,
            calibration=val,
            taken=keyed,
            files=files(__file__, local.__file__, rule.RULES, MODEL, levels.LOG, coll.MANIFEST),
        ),
    )
    print("Corner calibration", val["chosen"], Counter(m for k, m, n in keyed))
    check_net = coll.first.load(3)
    packet = read(INPUT)
    by = {}
    rows = packet["rows"]
    for k, r in rows.items():
        w = packet["photos"][r["source"]]
        p = Polygon(*r["start"])
        others = [translate(Polygon(*rows[j]["start"]), dx, dy) for j, dx, dy in r["peers"]]
        frame = coll.first.src.photo(w)
        opts = local.options(p, frame, r["g"], check_net)
        by[k] = [
            dict(shape=dump(q), kind="corner", x=x, block=safety(p, q, r["g"], others))
            for q, x in opts
        ]
    if not BANK.exists():
        BANK.write_bytes(pickle.dumps(by, protocol=5))
    elif pickle.loads(BANK.read_bytes()) != by:
        raise ValueError("Corner drift")
    seal(LOCK, dict(files=files(INPUT, BANK, RULE), count=sum(map(len, by.values()))))
    print(read(LOCK)["count"], "draft corners")


if __name__ == "__main__":
    main()
