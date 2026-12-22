"""Learn to bridge a broken run with simulated and native evidence from separate roofs."""

import hashlib
import pickle
from collections import Counter

import numpy as np
from shapely import Polygon
from sklearn.ensemble import ExtraTreesRegressor

from .. import eave_continuation as span
from . import corner_eave_bearings as corner
from .reserve_eave_bearings import OUT, ROOT, SPLIT, files, parent, read, seal, verify

RULE = OUT / "side-rule.json"
MODEL = ROOT / "side.pkl"


def generate(y, g, key):
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:12], 16))
    v, t, n, d = span.arc.spans(y)
    for k in range(16):
        i = k % 4
        a, b, c, e = np.roll(v, -i, 0)
        width = span.arc.norm(b - a)
        height = span.arc.norm(c - b)
        if min(width, height) * g < 1.12:
            continue
        first = rng.uniform(0.02, 0.44)
        last = rng.uniform(0.6, 0.99)
        depth = min(rng.uniform(0.56, 2.35) / g, height * rng.uniform(0.3, 0.7))
        offsets = rng.uniform(0.0, 0.25)

        # Add jitter to the other sides and vary the density independently of the damage.
        def along(x, z):
            return np.linspace(x, z, rng.integers(2, 7), endpoint=False)

        other = np.vstack([along(b, c), along(c, e), along(e, a)])
        x = np.linspace(0, 1, rng.integers(7, 20), endpoint=False)
        centre = rng.uniform(first, last)
        u = np.maximum(
            0, np.minimum((x - first) / (centre - first), (last - x) / (last - centre))
        ) ** rng.uniform(0.34, 1.25)
        if k >= 8:
            # A tree may also interrupt a corner. The other end still supplies the width.
            u = np.maximum(u, np.clip((x - first) / (1 - first), 0, 1) * rng.uniform(0.32, 0.95))
        arm = b - a
        normal = -n[i] * depth
        raw = a + arm * x[:, None] + normal * u[:, None]
        start, end = a + first * arm, a + last * arm
        notch = np.array([a, start, start + normal, end + normal, end, b, c, e])
        box = Polygon(notch)
        for mode, z, truth in [
            ("interruption", np.vstack([raw, other]), y),
            (
                "recess",
                np.vstack(
                    [*[along(z, w) for z, w in zip(notch[:5], notch[1:6], strict=True)], other]
                ),
                box,
            ),
        ]:
            p = Polygon(z + rng.normal(0, (0.025 + offsets * 0.36) / g, z.shape))
            if p.is_valid and truth.is_valid and 0.62 < p.area / y.area < 1.18:
                yield mode, p, truth


def development(role):
    roles = read(SPLIT)["roles"]
    records = corner.coll.first.src.sources(role)
    actual = [z for z in read(parent.base.CACHE / "actual.json")["rows"] if roles[z["id"]] == role]
    scores = corner.coll.scores

    def sample(mode, p, y, r):
        g = r["g"]
        return dict(
            key=r["id"],
            mode=mode,
            base=scores(p, p, y, g),
            offers=[dict(kind="side", x=x, y=scores(p, q, y, g)) for q, x in span.profiles(p, g)],
        )

    for r in records:
        assert roles[r["id"]] == role
        for mode, p, y in corner.samples(r, actual):
            if mode in ("intact", "native", "noisy", "setback", "cut", "step", "missing", "leaves"):
                yield sample(mode, p, y, r)
        parts = r.get("parts", [])
        if parts and isinstance(parts[0], int):
            parts = [list(y.exterior.coords)[:-1] for _, y in corner.coll.first.src.examples(r)]
        for j, pts in enumerate(parts):
            if len(pts) == 4:
                for args in generate(Polygon(pts), r["g"], r["id"] + str(j) + "side"):
                    yield sample(*args, r)


def main():
    verify()
    rows = list(development("train"))
    valid = list(development("calibration"))
    assert not {z["key"] for z in rows} & {z["key"] for z in valid}
    names = sorted(next(o["x"] for r in rows for o in r["offers"]))
    inputs = corner.rule.vectors(rows, names)
    targets = np.array([corner.rule.targets(r, o) for r in rows for o in r["offers"]])
    weights = np.array(
        [
            3 if r["mode"] in ("intact", "native", "setback", "recess") else 1
            for r in rows
            for o in r["offers"]
        ]
    )
    net = ExtraTreesRegressor(
        n_estimators=120,
        max_depth=14,
        max_features=0.75,
        min_samples_leaf=5,
        random_state=611,
        n_jobs=1,
    ).fit(inputs, targets, sample_weight=weights)
    if not MODEL.exists():
        MODEL.write_bytes(pickle.dumps(net, protocol=5))
    net2 = pickle.loads(MODEL.read_bytes())
    np.testing.assert_array_equal(net.predict(inputs), net2.predict(inputs))
    corner.rate(valid, names, net2)
    # Filter on a corner check and a clean roof check, independent of the example's identity.
    results = corner.rule.calibrate(valid, None)
    print(results["chosen"])

    def describe(rows):
        return dict(
            count=len(rows),
            modes=Counter(z["mode"] for z in rows),
            n=sum(len(r["offers"]) for r in rows),
            sites=len({z["key"] for z in rows}),
        )

    decision = Counter(
        z["mode"] for z in valid if any(o["score"] >= results["threshold"] for o in z["offers"])
    )
    print(describe(rows), describe(valid), decision)
    seal(
        RULE,
        dict(
            validation=results,
            names=names,
            train=describe(rows),
            cal=describe(valid),
            taken=decision,
            files=files(
                OUT / "continuation.md",
                OUT / "scores.json",
                MODEL,
                SPLIT,
                __file__,
                span.__file__,
                corner.RULE,
            ),
        ),
    )


if __name__ == "__main__":
    main()
