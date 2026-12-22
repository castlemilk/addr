"""Score a whole connected perimeter against leaving it alone, using development roofs only."""

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_connected_choices as geometry
from ..roof_surface_repair import partition
from . import material_connected_eaves as prep
from .reserve_connected_eaves import OUT, SEED, WORK, check, data, digest, read, save

WEIGHTS = WORK / "choices.joblib"
FIT = OUT / "selection.json"
NAMES = ("native", "joint", "geometry", "registered", "patch", "cover", "material", "return")


def view(group):
    source = prep.load_first(group)
    file = WORK / ("material-" + group + ".joblib")
    meta = read(file.with_suffix(".json"))
    if digest(file) != meta["sha"] or meta["source"] != prep.signature():
        raise ValueError("Unverified material")
    yield from zip(source, joblib.load(file), strict=True)


def stats(x, q):
    # The previous footprint, both image readings and this candidate all inhabit the same plane.
    d = (x ^ q).area
    return [d / max(x.area, 1.0e-6), x.hausdorff_distance(q) / np.sqrt(x.area), q.area / x.area]


def alternatives(r, b):
    p, g = r["p"], r["g"]
    options = []
    all_candidates = r["options"] + b["choices"]
    raw = {k: q for k, q, _ in all_candidates}
    common = np.r_[
        geometry.structural(p, g),
        r["info"]["axes"][2:],
        r["info"]["correlation"],
        np.linalg.norm(r["info"]["offset"]) * g,
    ]
    for k, q, features in all_candidates:
        if any(h.equals(q) for _, h, _ in options):
            continue
        support = np.r_[
            [stats(raw.get(i, p), q) for i in ("native", "joint", "geometry", "cover")]
        ].ravel()
        extra = (q - p).area * g * g
        cut = (p - q).area * g * g
        h = np.r_[
            common,
            np.eye(len(NAMES))[NAMES.index(k)],
            extra,
            cut,
            stats(p, q),
            geometry.structural(q, g),
            support,
            np.pad(features, (0, 180 - len(features))),
        ]
        options.append((k, q, h))
    levels = []
    for index, target in enumerate([r["highest"], b["rectangle"]]):
        v, _ = partition(p, target)
        if p.area - v.area < 0.018 * p.area:
            continue
        vec = np.r_[
            common,
            index,
            b["confidence"],
            geometry.structural(v, g),
            stats(p, v),
            stats(r["highest"], v),
            stats(raw.get("cover", p), v),
            stats(b["rectangle"] if b["rectangle"] is not None else p, v),
        ]
        levels.append((["upper", "rectangle"][index], v, vec))
    return options, levels


def labels(group):
    if group not in ("train", "calibration"):
        raise ValueError("No evaluation labels in fit")
    rows = data(group)
    examples = {}
    for j in read(prep.first.META)[group]["indices"]:
        x = rows[j]["input"]
        for name, p, y in prep.first.experiments(rows[j], j, group):
            examples[x["id"], name] = (p, y)
    return examples


def outcome(p, q, y, g):
    removed = p - q
    added = q - p
    over = (added - y).area / max(added.area, 1.0e-6) if added.area * g * g > 0.01 else 0.0
    loss = (removed & y).area / max(removed.area, 1.0e-6) if removed.area * g * g > 0.01 else 0.0
    change = q.intersection(y).area / q.union(y).area - p.intersection(y).area / p.union(y).area
    wrong = change <= 0 or loss > 0.35 or over > 0.35
    return [
        float(change > 0.002),
        float(not wrong),
        float(wrong),
        float(np.clip(change, -0.2, 0.2)),
    ]


def examples(group):
    refs = labels(group)
    cases = [[], []]
    for a, b in view(group):
        name = a["kind"]
        p, y = refs[a["code"], name]
        if not a["p"].equals(p):
            raise ValueError("Unpaired input")
        options, levels = alternatives(a, b)
        cases[0].append((name, [(v, outcome(p, q, y, a["g"])) for _, q, v in options]))
        if name == "intact":
            top = refs.get((a["code"], "upper"), (p, p))[1]
            cases[1].append(
                (
                    "single" if p.equals(top) else "split",
                    [(v, outcome(p, q, top, a["g"])) for _, q, v in levels],
                )
            )
    return cases


def score(estimator, x):
    prob, safe, risk, gain = estimator.predict(x).T
    return 0.30 * prob + 0.70 * safe + 1.4 * gain


def fit(train, calibration):
    x, y = zip(*(v for _, case in train for v in case), strict=True)
    forest = ExtraTreesRegressor(
        n_estimators=112, min_samples_leaf=3, max_depth=20, random_state=SEED, n_jobs=3
    )
    forest.fit(np.stack(x), np.array(y))
    forest.n_jobs = 1
    scores = iter(score(forest, np.stack([v for _, case in calibration for v, _ in case])))
    chosen = []
    for tag, items in calibration:
        if not items:
            continue
        offers = [(float(next(scores)), label) for vec, label in items]
        rating, label = max(offers, key=lambda t: t[0])
        chosen.append((rating, label, tag))
    grid = []
    for i in range(10, 141, 5):
        values = [(s, k) for z, s, k in chosen if z >= i * 0.01]
        grid.append(
            dict(
                cutoff=i * 0.01,
                n=len(values),
                falseMoves=sum(int(s[2]) for s, k in values),
                controls=sum(k in ("intact", "single") for s, k in values),
                gain=sum(s[3] for s, k in values),
            )
        )
    safe = max(
        (t for t in grid if not t["controls"] and t["falseMoves"] <= 0.05 * t["n"]),
        key=lambda t: t["gain"],
    )
    exploratory = max(grid, key=lambda t: t["gain"])
    return forest, dict(
        n=len(train),
        calibration=len(calibration),
        options=len(x),
        chosen=safe,
        review=exploratory,
        sweep=grid,
    )


def choices(models, rows):
    offers = [alternatives(a, b) for a, b in rows]
    for i in range(2):
        items = [v for pair in offers for _, _, v in pair[i]]
        ratings = iter(score(models[i], np.stack(items)) if items else [])
        for pair in offers:
            pair[i][:] = sorted(
                [(k, q, float(next(ratings))) for k, q, _ in pair[i]], key=lambda t: -t[2]
            )
    return offers


def main():
    check()
    if FIT.exists():
        raise FileExistsError(FIT)
    train = examples("train")
    print("development rows", len(train[0]))
    validation = examples("calibration")
    models, results = zip(
        *(fit(t, v) for t, v in zip(train, validation, strict=True)), strict=True
    )
    joblib.dump(models, WEIGHTS, compress=2)
    save(
        FIT,
        dict(
            full=results[0],
            upper=results[1],
            files={
                str(p): digest(p)
                for p in [
                    WEIGHTS,
                    Path(__file__),
                    WORK / "material-train.json",
                    WORK / "material-calibration.json",
                    prep.first.META,
                ]
            },
        ),
    )
    for v in results:
        print(v["chosen"], v["review"])


if __name__ == "__main__":
    main()
