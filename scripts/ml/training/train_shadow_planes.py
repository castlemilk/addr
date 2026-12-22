"""Learn simultaneous plane intersections using a different set of roofs from evaluation."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_plane_roles as parent
from .. import roof_shadow_evidence as core
from . import train_pitch_meetings as prior
from .shadow_plane_sources import OUT, WORK
from .validate_valley_geographies import digest, read, write

MODEL = core.planes.MODEL.with_name("shadow-planes-v1")


def collect_one(r):
    photo = prior.image(r)
    roof = Polygon(r["eave"]["ring"], r["eave"]["holes"])
    g = r["metresPerPixel"]
    fit = core.planes.registration.locate(photo, roof, g)
    batch = core.bank(photo, roof, g, np.array(fit["offset"] if fit else [0.0, 0.0]))
    if not batch:
        return
    plan, indices, p, x = batch
    hits = prior.reference_pairs(p, prior.survey_lines(r, "valley")).any(1)
    others = np.vstack([prior.survey_lines(r, k) for k in ("ridge", "hip", "step")])
    wrong = prior.reference_pairs(p, others).any(1)
    arms = np.asarray([plan.points[[a, b]] for a, b, _ in plan.edges])
    valid = prior.reference_pairs(
        arms, np.vstack([prior.survey_lines(r, k) for k in ("ridge", "hip", "valley")])
    ).any(1)
    support = []
    for idx in indices:
        junction = plan.edges[idx][1]
        support.append(
            any(valid[j] and junction in t[:2] for j, t in enumerate(plan.edges) if j != idx)
        )
    return x, np.column_stack([hits, support, wrong]), len(x), bool(fit)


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
            valleys=int(y[:, 0].sum()),
            connected=int((y[:, 0] & y[:, 1]).sum()),
            rivals=int(y[:, 2].sum()),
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
    w = np.where(y[:, 0], 3.0 + 2.0 * y[:, 1], 1.0 + y[:, 2]) / np.maximum(
        1.0, (np.repeat(n, n) / 6) ** 0.5
    )
    clf = HistGradientBoostingClassifier(
        max_iter=110,
        max_leaf_nodes=10,
        min_samples_leaf=12,
        max_depth=7,
        learning_rate=0.09,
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
    dest = MODEL.with_suffix(".npz")
    prior.write_atomic_npz(dest, weights)
    info = dict(
        sha256=digest(dest),
        version=MODEL.name,
        train=summary,
        parent=parent.weights()[0]["sha256"],
    )
    write(OUT / "training.json", info)
    print(info["sha256"], summary["valleys"], len(x), flush=True)


POLICIES = [
    dict(minArm=a, peak=p, single=s, weak=weak)
    for p in (0.52, 0.68, 0.82)
    for a in (0.13, 0.21, 0.27)
    for s in (1.01, 0.8, 0.55)
    for weak in (0.0, 0.01, 0.025, 0.04, 0.05)
]


def validate(job):
    from .. import roof_shadow_planes as model
    from .plane_intersection_sources import WORK as prev
    from .valley_span_metrics import measure

    r, sha = job
    path = prev / "dev" / (r["id"] + ".json")
    if digest(path) != sha:
        raise ValueError("Stale development drawing")
    z = read(path)
    photo = prior.image(r)
    g = z["g"]
    shape = Polygon(z["shape"]["ring"], z["shape"]["holes"])
    graph = parent.revise(core.planes.revise(z["graph"], photo, shape, g), photo, shape, g)
    refs = prior.survey_lines(r, "valley").tolist()

    def metric(h):
        s = measure(refs, prior.cal.judge.metric_lines(core.planes.base.previous(h), g))
        return np.array(
            [
                s["marked"] - len(s["matches"]),
                s["drawn"] - len(s["matches"]),
                s["coveredM"],
                s["unsupportedM"],
            ]
        )

    with np.load(MODEL.with_suffix(".npz")) as data:
        q = model.propose(graph, photo, shape, g, dict(data))
    before = metric(graph)
    memo = {None: before}
    rows = [before]
    for policy in POLICIES:
        key = model.choice(q, policy)
        if key not in memo:
            memo[key] = metric(model.apply(graph, shape, g, q, key))
        rows.append(memo[key])
    return np.array(rows)


def calibrate():
    from .plane_intersection_sources import WORK as prev

    _, dev = prior.groups()
    info = read(OUT / "training.json")
    info["wing"] = read(OUT / "wings.json")
    seal = read(prev / "dev/seal.json")
    if (
        digest(MODEL.with_suffix(".npz")) != info["sha256"]
        or seal["weights"] != core.planes.weights()[0]["sha256"]
    ):
        raise ValueError("Changed weights")
    jobs = [(r, seal["files"][r["id"]]) for r in dev if r["id"] in seal["files"]]
    with ProcessPoolExecutor(4, initializer=prior.initialise_runtime) as pool:
        results = list(pool.map(validate, jobs, chunksize=12))
    scores = np.sum(results, axis=0)

    def loss(q):
        return 3 * q[0] + 2.5 * q[1] - 0.18 * q[2] + 0.12 * q[3]

    safe = [
        i
        for i in range(len(POLICIES))
        if scores[i + 1, 0] <= scores[0, 0]
        and scores[i + 1, 1] <= scores[0, 1]
        and scores[i + 1, 2] >= scores[0, 2]
        and not np.any(np.array(results)[:, i + 1, 0] > np.array(results)[:, 0, 0])
    ]
    if not safe:
        raise ValueError("No safe threshold")
    k = min(safe, key=lambda i: loss(scores[i + 1]))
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
    write(MODEL.with_suffix(".json"), info)
    write(OUT / "calibration.json", info["calibration"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    stages = dict(collect=collect, fit=fit, calibrate=calibrate)
    parser.add_argument("stage", choices=stages)
    stages[parser.parse_args().stage]()
