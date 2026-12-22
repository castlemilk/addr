"""Train on separate buildings and calibrate using intact controls and known sections."""

from pathlib import Path

import numpy as np
from shapely import Polygon, from_wkt
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_wall_detector as live
from .collect_wall_sections import OUT, collected, digest, paths, prev, versions, write
from .train_lower_returns import numeric


def dataset(g):
    if g not in ("fit", "validation"):
        raise ValueError("Development only")
    for job in paths(g):
        _, t, s, *_ = job
        items, near, _ = prev.inputs(t, s)
        for r, a, y in zip(collected(job), items, prev.labels(t, s), strict=True):
            uid = r["uid"]
            if uid != a["uid"] or uid != y["uid"]:
                raise ValueError("Different example")
            p = from_wkt(a["p"])
            target = from_wkt(y["reference"]).difference(p)
            labels = []
            for q in r["bank"]:
                if y["kind"] == "intact":
                    labels.append([0.0, 0.0])
                    continue
                part = Polygon(q["ring"])
                hit = part.intersection(target).area
                labels.append([hit / part.area, hit / target.area])
            yield dict(
                uid=uid,
                tile=t,
                kind=y["kind"],
                p=p,
                near=near[uid],
                bank=r["bank"],
                labels=np.asarray(labels).reshape(-1, 2),
            )


def train():
    features = []
    targets = []
    ids = set()
    tiles = set()
    for v in dataset("fit"):
        ids.add(v["uid"])
        tiles.add(v["tile"])
        features.extend([r["x"] for r in v["bank"]])
        targets.extend(v["labels"])
    x = np.array(features, "f4")
    precision, recall = np.array(targets).T
    match = np.minimum(precision, recall)
    y = 0.6 * (match >= 0.65) + 0.4 * match
    # Limit the many near-identical ground negatives per wall. Keep all hard
    # negatives that could actually be selected or overlap the missing section.
    use = (
        np.array([live.evidence(f) for f in x])
        | (match > 0.02)
        | (np.random.default_rng(31).random(len(x)) < 0.18)
    )
    model = ExtraTreesRegressor(
        n_estimators=104,
        max_depth=15,
        min_samples_leaf=5,
        max_features=0.50,
        n_jobs=2,
        random_state=127,
    )
    model.fit(x[use], y[use], sample_weight=np.where(match[use] >= 0.65, 3.0, 1.0))
    w = numeric(model)
    cal = list(dataset("validation"))
    if any(v["uid"] in ids or v["tile"] in tiles for v in cal):
        raise ValueError("Repeat roof")
    v = np.asarray([r["x"] for a in cal for r in a["bank"]], "f4")
    scores = live.score(v, w)
    np.testing.assert_allclose(scores, model.predict(v), atol=1e-6)
    scores = np.split(scores, np.cumsum([len(r["bank"]) for r in cal])[:-1])
    candidates = []
    for a, s in zip(cal, scores, strict=True):
        top = live.shortlist(a["p"], a["bank"], 0.125, a["near"], s)
        if top:
            b = top[0]
            quality = a["labels"][b["index"]]
            candidates.append(
                dict(
                    score=b["score"],
                    uid=a["uid"],
                    kind=a["kind"],
                    clearance=b["clearance"],
                    second=top[1]["score"] if len(top) > 1 else 0,
                    match=bool(min(quality) >= 0.65),
                    wrong=bool(quality[0] < 0.65),
                )
            )
    grid = []
    for margin in [0.0, 0.05, 0.12]:
        for cutoff in np.arange(0.15, 0.86, 0.025).round(3):
            chosen = [
                r for r in candidates if r["score"] >= cutoff and r["score"] - r["second"] >= margin
            ]
            hits = sum(r["match"] for r in chosen)
            bad = sum(r["wrong"] for r in chosen)
            grid.append(dict(limit=float(cutoff), margin=margin, n=len(chosen), hits=hits, bad=bad))
    valid = [t for t in grid if t["n"] >= 5 and t["hits"] >= 0.75 * t["n"]]
    best = max(
        valid,
        key=lambda t: (t["hits"] - 2 * t["bad"], t["hits"], -t["margin"], t["limit"]),
        default=None,
    )
    print(len(ids), len(cal), len(x), use.sum(), sum(match >= 0.65), len(candidates), best)
    print([r for r in grid if r["margin"] == 0 and round(r["limit"] * 100) % 10 == 0])
    np.savez_compressed(OUT / "walls.npz", **w)
    write(OUT / "validation.json", candidates)
    write(
        OUT / "selector.json",
        dict(
            versions=versions(),
            trainer=digest(Path(__file__)),
            weights=digest(OUT / "walls.npz"),
            buildings=len(ids),
            calibration=len(set(r["uid"] for r in cal)),
            proposals=int(use.sum()),
            positive=int(sum(match >= 0.65)),
            rule=best,
            grid=grid,
        ),
    )


if __name__ == "__main__":
    train()
