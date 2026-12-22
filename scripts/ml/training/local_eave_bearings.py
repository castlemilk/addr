"""Learn the local geometry of one interrupted eave from unconnected development roofs."""

import hashlib
import pickle
from collections import Counter

import numpy as np
from shapely import Polygon
from sklearn.ensemble import ExtraTreesRegressor

from .. import eave_bridges as bridge
from . import corner_eave_bearings as corner
from .data_level_contours import dump
from .reserve_eave_bearings import OUT, ROOT, SPLIT, WORK, files, parent, read, seal, verify

MODEL = ROOT / "bridges.pkl"
RULE = OUT / "bridge-rule.json"
EXTRA = WORK / "uneven.json"
GOLD = WORK / "uneven-gold.json"


def manufacture(p, g, key):
    rng = np.random.default_rng(int(hashlib.sha256((key + "arcs").encode()).hexdigest()[:12], 16))
    v, t, n, d = bridge.spans(p)
    for i in rng.permutation(len(v)):
        if d[i] * g < 3.1:
            continue
        a, b, *rest = np.roll(v, -i, axis=0)
        width = rng.uniform(0.29, 0.77)
        start = rng.uniform(0.055, 0.945 - width)
        depth = min(rng.uniform(0.45, 2.9) / g, d[i] * width * 0.62)
        u = np.linspace(0, 1, int(rng.integers(6, 21)))
        peak = rng.uniform(0.15, 0.85)
        profile = np.clip(np.minimum(u / peak, (1 - u) / (1 - peak)), 0, 1) ** rng.uniform(
            0.42, 1.24
        )
        top = a + (b - a) * (start + u * width)[:, None]
        for mode in ["broken", "setback", "angle"]:
            if mode == "broken":
                trace = top - depth * profile[:, None] * n[i]
            elif mode == "setback":
                trace = top[[0, 0, -1, -1]] - np.array([0, 1, 1, 0])[:, None] * depth * n[i]
            else:
                # A genuine clipped corner or short wing has straight flanks.
                trace = np.array([top[0], top[len(u) // 2] - depth * n[i], top[-1]])
            y = p if mode == "broken" else Polygon(np.vstack([a, trace, b, *rest]), p.interiors)
            z = trace + rng.normal(0, rng.uniform(0.008, 0.092) / g, trace.shape)
            q = Polygon(np.vstack([a, z, b, *rest]), p.interiors)
            if q.is_valid and y.is_valid and q.area / p.area > 0.65:
                yield mode, q, y


def cases(role):
    roles = read(SPLIT)["roles"]
    actual = [z for z in read(parent.base.CACHE / "actual.json")["rows"] if roles[z["id"]] == role]
    for r in corner.coll.first.src.sources(role):
        assert roles[r["id"]] == role
        g = r["g"]
        for scope, y in corner.coll.first.src.examples(r):
            yield r["id"], g, "intact", y, y
            for x in manufacture(y, g, r["id"] + scope):
                yield r["id"], g, *x
        for z in actual:
            if z["id"] == r["id"]:
                yield r["id"], g, "native", Polygon(*z["start"]), Polygon(*z["truth"])


def sample(role):
    rows = []
    score = corner.coll.scores
    for key, g, mode, p, y in cases(role):
        rows.append(
            dict(
                key=key,
                mode=mode,
                base=score(p, p, y, g),
                offers=[
                    dict(kind="bridge", x=x, y=score(p, q, y, g)) for q, x in bridge.offers(p, g)
                ],
            )
        )
    return rows


def train():
    verify()
    rows = sample("train")
    cal = sample("calibration")
    assert not {r["key"] for r in rows} & {r["key"] for r in cal}
    names = sorted(next(o["x"] for z in rows for o in z["offers"]))
    x = corner.rule.vectors(rows, names)
    y = np.array([corner.rule.targets(z, o) for z in rows for o in z["offers"]])
    model = ExtraTreesRegressor(
        n_estimators=96,
        max_features=0.65,
        min_samples_leaf=5,
        max_depth=12,
        n_jobs=1,
        random_state=871,
    ).fit(x, y)
    if not MODEL.exists():
        MODEL.write_bytes(pickle.dumps(model, protocol=5))
    net = pickle.loads(MODEL.read_bytes())
    np.testing.assert_array_equal(net.predict(x), model.predict(x))
    corner.rate(cal, names, net)
    results = corner.rule.calibrate(cal, None)

    def describe(batch):
        return dict(
            n=len(batch),
            sites=len({z["key"] for z in batch}),
            options=sum(len(z["offers"]) for z in batch),
            modes=Counter(z["mode"] for z in batch),
        )

    detail = dict(train=describe(rows), cal=describe(cal))
    print(detail, results["chosen"])
    seal(
        RULE,
        dict(
            **detail,
            names=names,
            criteria=results,
            files=files(
                __file__,
                bridge.__file__,
                MODEL,
                OUT / "straight.md",
                OUT / "side-scores.json",
                SPLIT,
                corner.RULE,
            ),
        ),
    )


def challenge():
    # An unseen outline perturbation uses a skewed double dip and unequal flanks.
    # Replace only the archived artificial seed outlines. Keep raw pixels.
    roster = read(parent.base.WORK / "artificial-truth.json")
    from .reserve_eave_bearings import INPUT

    rows = read(INPUT)["rows"]
    extra = {}
    gold = {}
    for key, z in roster.items():
        if z["mode"] != "intact":
            continue
        r = rows[key]
        assert r["start"] == z["target"]
        p = Polygon(*r["start"])
        g = r["g"]
        v, t, n, d = bridge.spans(p)
        rng = np.random.default_rng(
            int(hashlib.sha256((key + "uneven").encode()).hexdigest()[:12], 16)
        )
        for j in rng.permutation(len(v)):
            if d[j] * g < 3.5:
                continue
            a, b, *rest = np.roll(v, -j, axis=0)
            along = np.array([0, 0.095, 0.21, 0.33, 0.57, 0.69, 0.71, 0.91, 1])
            profile = np.array([0, 0.30, 0.87, 1, 0.61, 0.84, 0.83, 0.48, 0])
            length = rng.uniform(0.26, 0.62)
            u = rng.uniform(0.06, 0.94 - length) + along * length
            top = a + u[:, None] * (b - a)
            depth = min(length * d[j] * 0.38, rng.uniform(0.67, 1.83) / g)
            gap = top - n[j] * profile[:, None] * depth + rng.normal(0, 0.055 / g, top.shape)
            recess = top[[0, 0, -1, -1]] - n[j] * depth * np.array([0, 1, 1, 0])[:, None]
            damaged, real = [
                Polygon(np.vstack([a, pts, b, *rest]), p.interiors) for pts in [gap, recess]
            ]
            if (
                not damaged.is_valid
                or not real.is_valid
                or damaged.hausdorff_distance(p) * g <= 0.35
            ):
                continue
            for mode, q, y in [("gap", damaged, p), ("recess", real, real)]:
                k = f"long{len(extra):04d}"
                extra[k] = dict(source=r["source"], g=g, start=dump(q), peers=[])
                gold[k] = dict(
                    group="uneven_" + mode, title=r["source"] + " · " + mode, truth=dump(y)
                )
            break
    seal(EXTRA, extra)
    seal(GOLD, gold)
    print(len(extra), len({r["source"] for r in extra.values()}))


if __name__ == "__main__":
    train()
    challenge()
