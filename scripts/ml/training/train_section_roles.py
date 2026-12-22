"""Train the selector and set a conservative operating point on disjoint validation roofs."""

from pathlib import Path

import numpy as np
from shapely import from_wkt
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_section_roles as model
from . import collect_section_roles as bank
from .reserve_contact_check import digest, write
from .reserve_section_roles import OUT
from .score_lower_sections import measure
from .train_lower_returns import numeric


def collect(group):
    if group not in bank.data.DEV:
        raise ValueError("Only fit or validation data")
    xs, ys, blocks = [], [], []
    ids, photos, tiles = set(), set(), set()
    for job in bank.jobs(group):
        tiles.add(job[1])
        src = bank.data.inputs(job)[0]
        refs = bank.data.prev.labels(job[1], job[2])
        for item, r, t, obs in zip(src, bank.data.load(job), refs, bank.load(job), strict=True):
            if not item["uid"] == r["uid"] == t["uid"] or item["sha"] != r["sha"]:
                raise ValueError("Different roof")
            ids.add(r["uid"])
            photos.add(r["sha"])
            if not obs:
                continue
            p, ref = from_wkt(item["p"]), from_wkt(t["reference"])
            start = len(xs)
            for q, m in zip(r["candidates"], obs, strict=True):
                xs.append(model.features(p, q, m, bank.data.G))
                z = measure(p, ref, q, bank.data.G, [])
                a = z["matchedM2"]
                ys.append([a / (a + z["excessM2"]), a / max(0.01, a + z["missingM2"])])
            blocks.append((p, ref, r["candidates"], obs, slice(start, len(xs))))
    return np.array(xs, "f4"), np.array(ys), blocks, dict(ids=ids, photos=photos, tiles=tiles)


def grade(blocks, values, threshold):
    stats = dict(
        threshold=float(threshold), recovered=0, false=0, matchedM2=0.0, excessM2=0.0, drawn=0
    )
    for p, ref, rows, obs, sl in blocks:
        choice, _ = model.decide(p, bank.data.G, rows, obs, values[sl], threshold)
        if choice:
            met = measure(p, ref, choice, bank.data.G, [])
            stats["drawn"] += 1
            for key in ("recovered", "false", "matchedM2", "excessM2"):
                stats[key] += met[key]
    return stats


def train():
    if (OUT / "locked.json").exists():
        raise ValueError("Preserve the frozen evaluation")
    x, y, _, fit = collect("fit")
    test, _, cases, cal = collect("validation")
    if any(fit[k] & cal[k] for k in fit):
        raise ValueError("Calibration leak")
    good = y.min(1) >= 0.65
    target = 0.35 * good + 0.45 * y[:, 0] + 0.20 * y.min(1)
    net = ExtraTreesRegressor(
        n_estimators=240,
        max_features=0.38,
        max_depth=15,
        min_samples_leaf=2,
        n_jobs=2,
        random_state=271,
    )
    net.fit(x, target, sample_weight=1 + 2 * good)
    weights = numeric(net)
    values = model.previous.rank.tree_predict(test, weights)
    np.testing.assert_allclose(values, net.predict(test))
    grid = [grade(cases, values, t) for t in np.arange(0.2, 0.86, 0.05).round(3)]
    clean = [t for t in grid if t["false"] == 0]
    if not clean or max(t["recovered"] for t in clean) == 0:
        raise ValueError("No clean setting")

    # Choose the middle of the best clean plateau to allow for score variation
    # on new sites. Re-evaluate the midpoint rather than interpolating metrics.
    def objective(t):
        return (t["recovered"], t["matchedM2"] - 2 * t["excessM2"])

    optimum = max(map(objective, clean))
    band = [r["threshold"] for r in clean if objective(r) == optimum]
    best = grade(cases, values, float(np.median(band)))
    if best["false"] or objective(best) != optimum:
        raise ValueError("Discontinuous calibration range")
    np.savez_compressed(OUT / "ranker.npz", **weights)
    write(
        OUT / "fit.json",
        dict(
            train=len(fit["ids"]),
            trainTiles=len(fit["tiles"]),
            rows=len(x),
            good=int(good.sum()),
            validation=len(cal["ids"]),
            validationRows=len(test),
            source=bank.signature(),
            policy=digest(Path(model.__file__)),
            model=digest(OUT / "ranker.npz"),
            trainer=digest(Path(__file__)),
            chosen=best,
            grid=grid,
            **{key: sorted(fit[key] | cal[key]) for key in fit},
        ),
    )
    print(len(x), int(good.sum()), len(test), best)
    for row in grid:
        print(row["threshold"], row["drawn"], row["recovered"], row["false"])


if __name__ == "__main__":
    train()
