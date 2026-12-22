"""Learn the last decision on independent development roofs in spatial folds."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from shapely.geometry import LineString, Polygon
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_plane_roles as roles
from . import train_pitch_meetings as prior
from .plane_intersection_sources import OUT, WORK
from .validate_valley_geographies import digest, read, write


def collect_one(job):
    row, signature = job
    path = WORK / "dev" / (row["id"] + ".json")
    if digest(path) != signature:
        raise ValueError("Stale graph")
    z = read(path)
    shape = Polygon(z["shape"]["ring"], z["shape"]["holes"])
    g = z["g"]
    graph = z["graph"]
    if not roles.eligible(graph, shape, g):
        return
    photo = prior.image(row)
    if z.get("fit"):
        graph = {
            **graph,
            "planeIntersections": dict(
                alignment=roles.planes.display_fit(graph, photo, g, z["fit"])
            ),
        }
    qs, x = roles.describe(graph, shape, g, photo)
    if not qs:
        return
    refs = prior.survey_lines(row, "valley")
    p = np.array([q["points"] for q in qs]) * g
    truth = prior.reference_pairs(p, refs).any(1)
    # Preserve even incomplete evidence of a valley instead of deleting
    # a short or offset line just because it missed the matching tolerance.
    buffered = [LineString(a).buffer(0.58, cap_style="flat") for a in refs]
    overlap = [max([0.0] + [s.intersection(LineString(v)).length for s in buffered]) for v in p]
    return dict(
        uid=row["id"],
        tile=row["spatialGroup"],
        x=x.tolist(),
        keys=[q["id"] for q in qs],
        target=truth.tolist(),
        support=overlap,
    )


def collect():
    _, dev = prior.groups()
    seal = read(WORK / "dev/seal.json")
    jobs = [(r, seal["files"][r["id"]]) for r in dev if r["id"] in seal["files"]]
    with ProcessPoolExecutor(5, initializer=prior.initialise_runtime) as pool:
        rows = [z for z in pool.map(collect_one, jobs, chunksize=6) if z]
    write(WORK / "roles.json", rows)
    print(
        len(rows),
        sum(len(q["keys"]) for q in rows),
        sum(sum(q["target"]) for q in rows),
        flush=True,
    )


def learner(x, y):
    clf = HistGradientBoostingClassifier(
        max_iter=70,
        max_leaf_nodes=5,
        max_depth=3,
        min_samples_leaf=12,
        learning_rate=0.091,
        l2_regularization=1.65,
        random_state=144,
        early_stopping=False,
    )
    clf.fit(x, y)
    return clf


def fit():
    rows = read(WORK / "roles.json")
    x = np.vstack([r["x"] for r in rows])
    tile = np.concatenate([np.repeat(r["tile"], len(r["keys"])) for r in rows])
    truth = np.concatenate([r["target"] for r in rows])
    overlap = np.concatenate([r["support"] for r in rows])
    current = x[:, 9] > 0.5
    # In each fold the new head sees neither labels nor predictions
    # from the tile whose lines it is evaluating.
    retain = truth | (overlap > 0.42)
    heads = {"keep": retain, "draw": truth}
    scores = {}
    weights = {}
    for name, y in heads.items():
        scores[name] = np.zeros(len(y))
        for k in sorted(set(tile)):
            fit = tile != k
            scores[name][~fit] = learner(x[fit], y[fit]).predict_proba(x[~fit])[:, 1]
        clf = learner(x, y)
        w = prior.export(clf)
        np.testing.assert_allclose(
            prior.model.parent.probability(x, w), clf.predict_proba(x)[:, 1], atol=1e-6
        )
        weights.update({name + "_" + key: value for key, value in w.items()})
    np.savez(WORK / "role-check.npz", x=x, y=truth, overlap=overlap, **scores)
    report = []
    for cutoff in [0.015, 0.025, 0.04, 0.06, 0.085, 0.12]:
        for keep_limit in [0.12, 0.2, 0.3, 0.4, 0.55]:
            down = (
                current
                & (scores["keep"] < keep_limit)
                & (scores["draw"] < cutoff)
                & (x[:, 4] < 0.25)
            )
            report.append(
                dict(
                    cut=cutoff,
                    portion=keep_limit,
                    toReview=int(down.sum()),
                    lost=int(truth[down].sum()),
                    protected=int(retain[down].sum()),
                    nearbyM=round(float(overlap[down].sum()), 3),
                )
            )
    # Select strictly on held-out development tiles. A zero-loss cut is required.
    keep = max([v for v in report if not v["protected"]], key=lambda v: v["toReview"])
    promote = []
    for cutoff in [0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.9, 0.95]:
        up = (~current) & (scores["draw"] >= cutoff) & (scores["keep"] >= cutoff) & (x[:, 4] > 0.32)
        promote.append(dict(cut=cutoff, selected=int(up.sum()), correct=int(truth[up].sum())))
    choose = min(
        [1.01] + [v["cut"] for v in promote if v["selected"] >= 2 and v["selected"] == v["correct"]]
    )
    dest = roles.MODEL.with_suffix(".npz")
    prior.write_atomic_npz(dest, weights)
    card = dict(
        version=roles.VERSION,
        sha256=digest(dest),
        parent=roles.planes.weights()[0]["sha256"],
        tiles=sorted(set(tile.tolist())),
        source=digest(prior.src.OUT / "calibration-annotations.jsonl.gz"),
        roofs=len(rows),
        lines=len(x),
        positives=int(truth.sum()),
        keepPositive=int(retain.sum()),
        existing=int(current.sum()),
        roles=digest(WORK / "roles.json"),
        keep=keep,
        promote=choose,
        byTileKeep=report,
        byTilePromote=promote,
    )
    write(roles.MODEL.with_suffix(".json"), card)
    write(OUT / "role-validation.json", card)
    print(card, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    stages = dict(collect=collect, fit=fit)
    parser.add_argument("stage", choices=stages)
    stages[parser.parse_args().stage]()
