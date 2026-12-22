"""Learn simultaneous plane intersections using a different set of roofs from evaluation."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_plane_intersections as model
from . import train_pitch_meetings as prior
from .plane_intersection_sources import OUT, WORK
from .validate_valley_geographies import digest, read, write


def labels(row, p):
    ref = prior.survey_lines(row, "valley")
    paths = p[:, [[0, 1], [0, 2]]].reshape(-1, 2, 2)
    hits = prior.reference_pairs(paths, ref).reshape(len(p), 2, -1)
    single = hits.any(2)
    pair = np.zeros(len(p), bool)
    if len(ref) > 1:
        deltas = np.linalg.norm(ref[:, None, :, None] - ref[None, :, None, :], axis=4).min((2, 3))
        linked = (deltas < 0.52) & (~np.eye(len(ref), dtype=bool))
        pair = (hits[:, 0] @ linked * hits[:, 1]).any(1)
    rivals = np.vstack([prior.survey_lines(row, k) for k in ("ridge", "hip", "step")])
    wrong = prior.reference_pairs(paths, rivals).reshape(len(p), 2, -1).any((1, 2))
    return np.column_stack([pair, single, wrong])


def collect_one(r):
    photo = prior.image(r)
    roof = Polygon(r["eave"]["ring"], r["eave"]["holes"])
    g = r["metresPerPixel"]
    fit = model.registration.locate(photo, roof, g)
    p, x = model.bank(photo, roof, g, np.array(fit["offset"] if fit else [0.0, 0.0]))
    if not len(p):
        return
    return x, labels(r, p), len(p), bool(fit)


def collect():
    train, _ = prior.groups()
    rows = []
    with ProcessPoolExecutor(5, initializer=prior.initialise_runtime) as pool:
        for i, b in enumerate(pool.map(collect_one, train, chunksize=5), 1):
            if b:
                rows.append(b)
            if i % 100 == 0:
                print(
                    i,
                    len(rows),
                    sum(q[2] for q in rows),
                    sum(q[1][:, 0].sum() for q in rows),
                    flush=True,
                )
    xx, yy, n, aligned = zip(*rows, strict=True)
    x, y = np.vstack(xx), np.vstack(yy)
    target = WORK / "pairs.npz"
    np.savez(target, x=x, y=y, n=n)
    write(
        OUT / "bank.json",
        dict(
            sha=digest(target),
            roofs=len(rows),
            roster=len(train),
            aligned=sum(aligned),
            features=x.shape[1],
            rows=len(x),
            pairs=int(y[:, 0].sum()),
            atLeastOne=int(y[:, 1:3].any(1).sum()),
            tiles=sorted({r["spatialGroup"] for r in train}),
            source=digest(prior.src.OUT / "train-annotations.jsonl.gz"),
        ),
    )


def fit():
    summary = read(OUT / "bank.json")
    path = WORK / "pairs.npz"
    if digest(path) != summary["sha"]:
        raise ValueError("Training data changed")
    with np.load(path) as b:
        x, y, n = b["x"], b["y"], b["n"]
    if not np.isfinite(x).all():
        raise ValueError("Invalid geometry")
    w = np.where(y[:, 0], 9.0, 1.0 + 1.3 * y[:, 3] + 0.5 * y[:, 1:3].any(1)) / np.maximum(
        1.0, (np.repeat(n, n) / 150) ** 0.55
    )
    clf = HistGradientBoostingClassifier(
        max_iter=155,
        max_leaf_nodes=22,
        max_depth=7,
        learning_rate=0.11,
        l2_regularization=1.7,
        random_state=744,
        early_stopping=False,
    )
    clf.fit(x, y[:, 0], sample_weight=w)
    weights = prior.export(clf)
    np.testing.assert_allclose(
        prior.model.parent.probability(x[::71], weights),
        clf.predict_proba(x[::71])[:, 1],
        atol=1e-6,
    )
    dest = model.MODEL.with_suffix(".npz")
    prior.write_atomic_npz(dest, weights)
    info = dict(
        sha256=digest(dest),
        version=model.VERSION,
        train=summary,
        parent=model.parent.weights()[0]["sha256"],
    )
    write(OUT / "training.json", info)
    print(info, flush=True)


def development(r):
    """Reconstruct the released prediction on calibration images only."""
    uid = r["id"]
    cal = prior.cal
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
        h = prior.model.parent.parent.apply(z["graph"], shape, g, b["p"], b["x"], b["score"])
    h = prior.model.parent.revise(h, photo, shape, g)
    h = prior.model.revise(h, photo, shape, g)
    h = model.parent.revise(h, photo, shape, g)
    candidates = []
    votes = []
    fit = None
    if model.parent.eligible({**h, "valleyStops": None}, shape, g):
        fit = model.registration.locate(photo, shape, g)
        offset = np.array(fit["offset"] if fit else [0.0, 0.0])
        p, x = model.bank(photo, shape, g, offset)
        if len(p):
            with np.load(model.MODEL.with_suffix(".npz")) as w:
                score = prior.model.parent.probability(x, dict(w))
            candidates = [
                dict(value=float(score[i]), points=p[i].tolist())
                for i in np.argsort(-score, kind="stable")
                if score[i] > 0.01
            ]
        data = model.parent.evidence(h, photo, shape, g, model.parent.weights()[1])
        if data:
            votes = [
                dict(c, start=c["start"].tolist(), tip=c["tip"].tolist(), axis=c["axis"].tolist())
                for c in data[0]
            ]
    file = WORK / "dev" / (uid + ".json")
    write(file, dict(graph=h, g=g, shape=z["shape"], candidates=candidates, votes=votes, fit=fit))
    return uid, digest(file)


def prepare():
    _, dev = prior.groups()
    (WORK / "dev").mkdir(exist_ok=True)
    files = {}
    with ProcessPoolExecutor(5, initializer=prior.initialise_runtime) as pool:
        for i, a in enumerate(pool.map(development, dev, chunksize=4), 1):
            if a:
                files[a[0]] = a[1]
            if i % 100 == 0:
                print(i, len(files), flush=True)
    write(
        WORK / "dev/seal.json", dict(weights=digest(model.MODEL.with_suffix(".npz")), files=files)
    )


POLICIES = [
    dict(move=m, one=o, both=b, stop=s)
    for m in [0.25, 0.45, 0.65]
    for o, b in [(0.35, 0.52), (0.5, 0.58), (0.65, 0.85), (0.9, 0.9)]
    for s in [0.55, 0.68, 0.83, 1.01]
]


def validate(job):
    from .valley_span_metrics import measure

    r, sha = job
    path = WORK / "dev" / (r["id"] + ".json")
    if digest(path) != sha:
        raise ValueError("Stale calibration drawing")
    z = read(path)
    graph = z["graph"]
    g = z["g"]
    shape = Polygon(z["shape"]["ring"], z["shape"]["holes"])
    refs = prior.survey_lines(r, "valley").tolist()

    def metric(h):
        s = measure(refs, prior.cal.judge.metric_lines(model.base.previous(h), g))
        return [
            s["marked"] - len(s["matches"]),
            s["drawn"] - len(s["matches"]),
            s["coveredM"],
            s["unsupportedM"],
        ]

    before = metric(graph)
    rows = [before]
    if (
        model.can_fit(graph, shape, g)
        and graph["roofForm"]["family"] == "mixed"
        and not graph.get("roofFaces")
        and len(model.base.previous(graph)) == 1
    ):
        delta = np.array(z["fit"]["offset"] if z["fit"] else [0.0, 0.0])
        cross = model.cross_gable(graph, shape, g, prior.image(r), delta)
        if cross:
            return np.array(rows + [metric(cross)] * len(POLICIES))
    memo = {}
    for policy in POLICIES:
        if not model.can_fit(graph, shape, g) or (not z["candidates"] and not z["votes"]):
            rows.append(before)
            continue
        decisions = tuple(
            (
                c["value"] >= policy["move"],
                c["value"] >= policy["one"],
                c["value"] >= policy["both"],
            )
            for c in z["candidates"]
        )
        key = (decisions, tuple(c["value"] >= policy["stop"] for c in z["votes"]))
        if key not in memo:
            h = model.apply(graph, shape, g, z["candidates"], z["votes"], policy)
            memo[key] = metric(h) if h is not graph else before
        rows.append(memo[key])
    return np.array(rows)


def calibrate():
    _, dev = prior.groups()
    info = read(OUT / "training.json")
    seal = read(WORK / "dev/seal.json")
    if (
        digest(model.MODEL.with_suffix(".npz")) != info["sha256"]
        or seal["weights"] != info["sha256"]
    ):
        raise ValueError("Changed weights")
    jobs = [(r, seal["files"][r["id"]]) for r in dev if r["id"] in seal["files"]]
    with ProcessPoolExecutor(4, initializer=prior.initialise_runtime) as pool:
        results = list(pool.map(validate, jobs, chunksize=12))
    scores = np.sum(results, axis=0)

    def loss(q):
        return 3 * q[0] + 1.5 * q[1] - 0.18 * q[2] + 0.12 * q[3]

    k = min(range(len(POLICIES)), key=lambda i: loss(scores[i + 1]))
    print(scores[0], scores[k + 1], POLICIES[k], flush=True)
    if loss(scores[k + 1]) > loss(scores[0]):
        raise ValueError("Development regression")
    info.update(
        policy=POLICIES[k],
        calibration=dict(
            tiles=sorted({r["spatialGroup"] for r in dev}),
            roster=len(dev),
            evaluated=len(results),
            source=digest(prior.src.OUT / "calibration-annotations.jsonl.gz"),
            fields=["misses", "false", "metres", "unsupportedMetres"],
            before=scores[0].round(4).tolist(),
            options=POLICIES,
            metrics=scores[1:].round(4).tolist(),
            selected=k,
        ),
    )
    write(model.MODEL.with_suffix(".json"), info)
    write(OUT / "calibration.json", info["calibration"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    stages = dict(collect=collect, fit=fit, prepare=prepare, calibrate=calibrate)
    parser.add_argument("stage", choices=stages)
    stages[parser.parse_args().stage]()
