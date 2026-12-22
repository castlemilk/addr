"""Rank laser-only candidates on independent tiles. Does not authorise joins."""

from pathlib import Path

import numpy as np
from shapely import area, from_wkt, intersection, polygons
from sklearn.ensemble import ExtraTreesRegressor

from ..roof_return_fit import tree_predict
from .laser_proposal_data import CACHE, DEV, NAME, OUT, digest, prev, read, versions, write
from .train_lower_returns import numeric


def bank(g):
    cache = read(CACHE / (g + "-laser.json"))
    if versions() != cache["versions"]:
        raise ValueError("Changed proposal generator")
    return cache["rows"]


def hits(row, truth, seed):
    arr = polygons([q["ring"] for q in row["bank"]])
    target = from_wkt(truth["reference"]).difference(from_wkt(seed["p"]))
    match = area(intersection(arr, target)) / np.maximum(area(arr), target.area)
    return match


def supervised(g):
    if g not in DEV:
        raise ValueError("Training inputs only")
    sets = bank(g)
    for t, s, *_ in prev.manifest(g):
        seeds = prev.inputs(t, s)[0]
        for row, truth, seed in zip(sets[t], prev.labels(t, s), seeds, strict=True):
            if not row["uid"] == truth["uid"] == seed["uid"]:
                raise ValueError("Bad mapping")
            if row["bank"]:
                yield (
                    row["uid"],
                    np.asarray([q["x"] for q in row["bank"]], "f4"),
                    hits(row, truth, seed),
                )


def predict(pack, weights):
    vec = np.array([q["x"] for row in pack for q in row["bank"]], dtype="f4")
    if len(vec) == 0:
        return [[] for row in pack]
    scores = tree_predict(vec, weights)
    return np.split(scores, np.cumsum([len(r["bank"]) for r in pack])[:-1])


def main():
    train = list(supervised("fit"))
    val = list(supervised("validation"))
    ids = {r[0] for r in train}
    held = {r[0] for r in val}
    if ids & held:
        raise ValueError("Repeated roof")
    x = np.concatenate([r[1] for r in train])
    y = np.concatenate([r[2] for r in train])
    forest = ExtraTreesRegressor(
        n_estimators=48,
        max_depth=11,
        min_samples_leaf=6,
        max_features=0.7,
        random_state=21,
        n_jobs=2,
    )
    forest.fit(x, 0.45 * y + 0.55 * (y >= 0.65), sample_weight=np.where(y >= 0.65, 6.0, 1.0))
    weights = numeric(forest)
    vx = np.concatenate([r[1] for r in val])
    z = tree_predict(vx, weights)
    np.testing.assert_allclose(forest.predict(vx), z, atol=1e-6)
    top = []
    for (_, _, quality), scores in zip(
        val, np.split(z, np.cumsum([len(r[1]) for r in val])[:-1]), strict=True
    ):
        k = scores.argmax()
        top.append((scores[k], quality[k] >= 0.65))
    grid = []
    for limit in np.arange(0.15, 0.96, 0.05):
        active = [hit for score, hit in top if score >= limit]
        grid.append(dict(score=round(float(limit), 2), count=len(active), hits=int(sum(active))))
    confident = [r for r in grid if r["hits"] >= 0.75 * r["count"] and r["hits"] >= 5]
    cutoff = confident[0]["score"] if confident else None
    np.savez_compressed(OUT / "laser.npz", **weights)
    model = dict(
        versions=versions(),
        script=digest(Path(__file__)),
        weights=digest(OUT / "laser.npz"),
        train=len(ids),
        candidates=len(x),
        matches=int(sum(y >= 0.65)),
        validation=len(held),
        grid=grid,
        limit=cutoff,
    )
    write(OUT / "laser-model.json", model)
    print(len(ids), len(held), len(y), cutoff)
    test = bank(NAME)
    pack = [r for batch in test.values() for r in batch]
    if {r["uid"] for r in pack} & (ids | held):
        raise ValueError("Test in train")
    preds = [np.asarray(row).tolist() for row in predict(pack, weights)]
    path = CACHE / "laser-scores.json"
    write(path, preds)
    write(
        OUT / "laser-run.json",
        dict(
            model=digest(OUT / "laser-model.json"),
            predictions=digest(path),
            candidates=digest(CACHE / (NAME + "-laser.json")),
            reserve=digest(OUT / "reserve.json"),
        ),
    )


if __name__ == "__main__":
    main()
