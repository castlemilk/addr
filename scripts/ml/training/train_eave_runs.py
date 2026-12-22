"""Fit a whole-run score on separate roofs, calibrating with intact roofs and actual omissions."""

from pathlib import Path

import numpy as np
from shapely import Polygon, from_wkt
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_eave_review as model
from . import collect_eave_runs as data
from .reserve_contact_check import digest, write
from .reserve_eave_runs import OUT
from .score_lower_sections import measure
from .train_lower_returns import numeric


def samples(group):
    if group not in data.DEV:
        raise ValueError(group)
    for job in data.jobs(group):
        cases = data.inputs(job)[0]
        for a, r, t in zip(cases, data.load(job), data.prev.labels(job[1], job[2]), strict=True):
            if not a["uid"] == r["uid"] == t["uid"] or a["sha"] != r["sha"]:
                raise ValueError("Image mismatch")
            yield job[1], r, from_wkt(a["p"]), from_wkt(t["reference"])


def fit():
    x = []
    y = []
    ids = set()
    tiles = set()
    hashes = set()
    for tile, r, p, t in samples("fit"):
        ids.add(r["uid"])
        tiles.add(tile)
        hashes.add(r["sha"])
        miss = t.difference(p)
        for q in r["candidates"]:
            extra = Polygon(q["outline"]).difference(p)
            hit = extra.intersection(miss).area
            a = hit / extra.area
            b = hit / max(1, miss.area)
            y.append(0.50 * float(min(a, b) >= 0.65) + 0.25 * min(a, b) + 0.25 * a)
            x.append(model.features(p, q, data.G))
    x = np.asarray(x, "f4")
    y = np.array(y)
    net = ExtraTreesRegressor(
        n_estimators=180,
        max_features=0.32,
        max_depth=15,
        min_samples_leaf=2,
        n_jobs=3,
        random_state=721,
    )
    net.fit(x, y, sample_weight=1 + 2 * (y > 0.5))
    w = numeric(net)
    np.testing.assert_allclose(model.tree_predict(x, w), net.predict(x))
    print(len(x), sum(y > 0.5), len(ids), len(tiles))
    tests = list(samples("validation"))
    if any(t in tiles or r["uid"] in ids or r["sha"] in hashes for t, r, _, _ in tests):
        raise ValueError("Test leak")
    rows = [
        (p, ref, model.classify(p, r["candidates"], data.G, w))
        for _, r, p, ref in tests
        if r["candidates"]
    ]
    return (
        w,
        rows,
        dict(
            train=len(ids),
            trainTiles=len(tiles),
            positives=int(sum(y > 0.5)),
            samples=len(y),
            validation=len(set(r["uid"] for _, r, _, _ in tests)),
            tiles=sorted(tiles | {t for t, *_ in tests}),
            ids=sorted(ids | {r["uid"] for _, r, _, _ in tests}),
            photos=sorted(hashes | {r["sha"] for _, r, _, _ in tests}),
        ),
    )


def calibration(rows):
    for threshold in np.arange(0.20, 0.91, 0.025).round(3):
        stats = dict(recovered=0, false=0, matchedM2=0.0, excessM2=0.0, extensions=0)
        for p, ref, q in rows:
            proposal = model.choose(q, threshold)
            if proposal:
                metrics = measure(p, ref, proposal, data.G, [])
                stats["extensions"] += int(proposal["extendedMetres"] >= 0.6)
                for k in ["recovered", "false", "matchedM2", "excessM2"]:
                    stats[k] += metrics[k]
        yield dict(threshold=float(threshold), **stats)


def main():
    if (OUT / "locked.json").exists():
        raise ValueError("Retain held out results")
    w, rows, meta = fit()
    grid = list(calibration(rows))
    for row in grid:
        print(" ".join(str(round(v, 2)) for v in row.values()))
    best = max(
        grid,
        key=lambda t: (
            t["recovered"] - 3 * t["false"],
            t["matchedM2"] - 2 * t["excessM2"],
            t["threshold"],
        ),
    )
    print("chosen", best)
    np.savez_compressed(OUT / "selector.npz", **w)
    write(
        OUT / "fit.json",
        dict(
            **meta,
            model=digest(OUT / "selector.npz"),
            source=data.source(),
            training=digest(Path(__file__)),
            policy=digest(Path(model.__file__)),
            chosen=best,
            grid=grid,
        ),
    )


if __name__ == "__main__":
    main()
