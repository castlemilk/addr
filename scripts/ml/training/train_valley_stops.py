"""Learn a second score for both ends of a valley, including shadowed outlets."""

import argparse

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import train_pitch_meetings as prior
from .validate_valley_geographies import digest, read, write
from .valley_stop_sources import OUT

VERSION = "valley-stops-v1"
MODEL = prior.model.MODEL.with_name(VERSION)


def fit():
    train, dev = prior.groups()
    card = prior.model.weights()[0]
    source = prior.WORK / "fit.npz"
    if digest(source) != card["train"]["bank"] or len(train) != card["train"]["roofs"]:
        raise ValueError("Input bank changed. Regenerate the pitch training proposals first.")
    with np.load(source, allow_pickle=False) as a:
        x, y, sizes = a["x"], a["y"], a["sizes"]
    match, other, quality = y.T
    # A permissive overlap match can end metres from the actual intersection.
    # A positive must reach BOTH ends within 75 cm. Retain plausible but
    # short and overshooting solutions as negatives even in a dark strip.
    good = quality >= np.exp(-(0.75**2) / 0.64)
    w = np.where(good, 6 + 4 * quality, 1 + 1.6 * match + other)
    w *= np.where((x[:, 4] < 0.14) & good, 1.45, 1)
    w /= np.maximum(1, (np.repeat(sizes, sizes) / 165) ** 0.5)
    print(len(train), len(dev), len(x), good.sum(), flush=True)
    learner = HistGradientBoostingClassifier(
        max_iter=155,
        max_leaf_nodes=24,
        max_depth=7,
        learning_rate=0.115,
        early_stopping=False,
        l2_regularization=1.8,
        random_state=743,
    )
    learner.fit(x, good, sample_weight=w)
    weights = prior.export(learner)
    np.testing.assert_allclose(
        prior.model.parent.probability(x[::36], weights),
        learner.predict_proba(x[::36])[:, 1],
        atol=1e-6,
    )
    target = MODEL.with_suffix(".npz")
    prior.write_atomic_npz(target, weights)
    info = dict(
        version=VERSION,
        sha256=digest(target),
        parent=card["sha256"],
        train={**card["train"], "precise": int(good.sum()), "endpointToleranceM": 0.75},
    )
    write(OUT / "training.json", info)
    print(info)


def develop(r):
    from shapely.geometry import Polygon

    from .. import roof_valley_stops as model
    from .valley_span_metrics import measure

    cal = prior.cal
    uid = r["id"]
    file = cal.CAL / (uid + ".json")
    if not file.exists():
        return
    z = read(file)
    if not z:
        return
    shape = Polygon(z["shape"]["ring"], z["shape"]["holes"])
    g = z["g"]
    photo = prior.image(r)
    with np.load(cal.CAL / (uid + ".npz")) as b:
        graph = prior.model.parent.parent.apply(z["graph"], shape, g, b["p"], b["x"], b["score"])
    graph = prior.model.parent.revise(graph, photo, shape, g)
    graph = prior.model.revise(graph, photo, shape, g)
    refs = prior.survey_lines(r, "valley").tolist()

    def run(h):
        s = measure(refs, cal.judge.metric_lines(model.base.previous(h), g))
        return np.array(
            [s["marked"] - len(s["matches"]), s["drawn"] - len(s["matches"]), s["coveredM"]]
        )

    before = run(graph)
    results = [before]
    if model.eligible(graph, shape, g):
        with np.load(MODEL.with_suffix(".npz")) as weights:
            features = model.evidence(graph, photo, shape, g, dict(weights))
        if features is not None:
            cross = (
                model.crossed(graph, photo, shape, g)
                if graph["roofForm"]["family"] == "pitched"
                else None
            )
            for policy in POLICIES:
                out = cross or model.apply(graph, shape, g, *features, policy)
                results.append(run(out))
    return np.array(results if len(results) > 1 else results * (1 + len(POLICIES)))


POLICIES = [
    dict(joint=j, weak=w, refit=t, add=a)
    for j, w, t, a in [
        (0.265, 0.30, 0.57, 0.85),
        (0.34, 0.30, 0.70, 0.88),
        (0.40, 0.15, 0.75, 0.93),
        (0.25, 0.20, 0.48, 0.75),
    ]
]


def calibrate():
    from concurrent.futures import ProcessPoolExecutor

    _, dev = prior.groups()
    info = read(OUT / "training.json")
    if digest(MODEL.with_suffix(".npz")) != info["sha256"]:
        raise ValueError("Changed weights")
    with ProcessPoolExecutor(5, initializer=prior.initialise_runtime) as pool:
        results = [v for v in pool.map(develop, dev, chunksize=6) if v is not None]
    scores = np.sum(results, axis=0)

    def utility(row):
        return 3 * row[0] + row[1] - 0.20 * row[2]

    k = min(range(len(POLICIES)), key=lambda i: utility(scores[i + 1]))
    if utility(scores[k + 1]) > utility(scores[0]):
        raise ValueError("Validation regression")
    info.update(
        policy=POLICIES[k],
        calibration=dict(
            tiles=sorted({r["spatialGroup"] for r in dev}),
            roster=len(dev),
            evaluated=len(results),
            source=digest(prior.src.OUT / "calibration-annotations.jsonl.gz"),
            fields=["misses", "false", "metres"],
            before=scores[0].round(4).tolist(),
            options=POLICIES,
            metrics=scores[1:].round(4).tolist(),
            selected=k,
        ),
    )
    write(MODEL.with_suffix(".json"), info)
    write(OUT / "calibration.json", info["calibration"])
    print(info["calibration"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fit", "calibrate"])
    args = parser.parse_args()
    (fit if args.stage == "fit" else calibrate)()
