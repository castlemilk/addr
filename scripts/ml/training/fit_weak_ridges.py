"""Fit old-flight and optical ridge evidence on training roofs and select thresholds on disjoint validation blocks."""

import argparse
import hashlib
import inspect
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import cv2
import numpy as np

from .. import fold_retrace
from .. import roof_height_ridges as model
from ..scene_training import atomic_json
from . import reserve_weak_ridge_roofs as src
from . import weak_ridge_cases as cases
from . import weak_ridge_heights as historic
from .calibrate_roof_axes import fingerprint
from .edit_crest_weights import write_atomic_npz
from .measure_weak_ridges import measured, totals
from .prepare_direct_valleys import digest
from .train_fold_retrace import jobs_for
from .train_valley_branches import export

WORK = src.WORK
WEIGHTS = model.REGISTRATION.with_suffix(".npz")


def matrix_job(req):
    key, ids = req
    cv2.setNumThreads(1)
    stamp = hashlib.sha256(
        (
            "\n".join(
                inspect.getsource(x) for x in (model.Surface, model.height_features, model.features)
            )
            + str(model.FEATURES)
            + str(sorted(ids))
            + digest(cases.__file__)
            + digest(historic.HEIGHTS)
            + digest(src.MANIFEST)
        ).encode()
    ).hexdigest()
    path = WORK / "train" / (key + ".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as cache:
            if str(cache["stamp"]) == stamp:
                return path
    items = (
        cases.fresh_cases("development")
        if key == "new-development"
        else cases.training_window(key, ids)
    )
    features = []
    labels = []
    roofs = []
    for c in items:
        roofs.append(c.id)
        p, _ = fold_retrace.extract(c.photo, c.roof, c.g)
        truth = c.classify(p)
        ok = truth >= 0
        if not ok.any():
            continue
        frame = model.parent.model.optical.Aerial(c.photo, c.roof, c.g)
        x = model.features(frame, c.history, p[ok])
        usable = x[:, 0] >= 0.36
        features.extend(x[usable])
        labels.extend((truth[ok][usable] == 1).astype(int))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic_npz(
        path,
        dict(
            stamp=np.array(stamp),
            x=np.array(features, np.float32).reshape(-1, len(model.FEATURES)),
            y=np.array(labels, np.uint8),
            ids=np.array(roofs, str),
        ),
    )
    print(key, len(roofs), len(features), flush=True)
    return path


def fit(workers):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    jobs = [(k, sorted(ids)) for k, split, ids, _ in jobs_for(WORK, 55) if split == "train"]
    jobs.append(("new-development", []))
    with ProcessPoolExecutor(workers) as pool:
        paths = list(pool.map(matrix_job, jobs))
    xx = []
    yy = []
    ids = []
    for path in paths:
        with np.load(path, allow_pickle=False) as c:
            xx.append(c["x"])
            yy.append(c["y"])
            ids.extend(c["ids"].tolist())
    x, y = np.concatenate(xx), np.concatenate(yy)
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated training roof")
    forest = HistGradientBoostingClassifier(
        max_iter=110,
        max_leaf_nodes=11,
        max_depth=4,
        min_samples_leaf=24,
        learning_rate=0.075,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=2039,
    )
    with threadpool_limits(limits=1):
        forest.fit(x, y)
    weights = export(forest)
    probe = x[:: max(1, len(x) // 256)]
    if not np.allclose(
        model.parent.model.forest_score(probe, weights, True),
        forest.predict_proba(probe)[:, 1],
        atol=1e-8,
    ):
        raise ValueError("Exported ridge weights differ from training inference")
    # Candidate thresholds are selected without looking at the 65 test roofs.
    return weights, dict(
        rows=len(y),
        positive=int(y.sum()),
        roofs=len(ids),
        ids=fingerprint([("Christchurch", i) for i in ids]),
    )


def prepare_case(c):
    base = model.parent.predict(c.photo, c.roof, c.g)
    frame = model.parent.model.optical.Aerial(c.photo, c.roof, c.g)
    apply = bool(model.parent.eave_groups(c.roof, c.g)) and not any(
        t.get("wingRidgeEdits") for t in (base, base["reviewCrests"])
    )
    return (
        c,
        base,
        frame,
        model.prepare(frame, c.history, base) if apply else None,
        c.references(),
        {},
    )


def replay(prepared, forest, policy):
    c, base, frame, bank, refs, cache = prepared
    draws = [
        model.update(
            t,
            model.actions(frame, bank, t, base["reviewCrests"], forest, policy)
            if bank is not None
            else [],
        )
        for t in (base, base["reviewCrests"])
    ]
    return dict(id=c.id, **measured(c, base, {**draws[0], "reviewCrests": draws[1]}, refs, cache))


def calibration(weights):
    examples = [prepare_case(c) for c in cases.fresh_cases("validation")]
    # The same thresholds apply to both tiers. Prefer strict settings when outcomes tie.
    trials = []
    for ridge, extra, down in product((0.55, 0.70, 0.84), (0.72, 0.84, 0.94), (0.22, 0.32)):
        if extra < ridge:
            continue
        policy = dict(ridge=ridge, add=extra, align=max(0.75, ridge), downhill=down)
        batch = [replay(c, weights, policy) for c in examples]
        results = totals(batch)
        trials.append(dict(policy=policy, results=results))

    def rank(t):
        levels = [t["results"][a] for a in ("automatic", "review")]
        duplicates = sum(a["newClosePairs"] + a["ridge"]["newDuplicates"] for a in levels)
        lost = sum(a[k]["lost"] for a in levels for k in cases.KINDS)
        gain = sum(a["ridge"]["gained"] for a in levels)
        removed = sum(a["ridge"]["v19"]["wrong"] - a["ridge"]["v20"]["wrong"] for a in levels)
        metres = sum(a["ridge"]["v20"]["coveredM"] - a["ridge"]["v19"]["coveredM"] for a in levels)
        return (
            -duplicates,
            -lost,
            int(removed >= 0),
            gain + 2 * removed,
            metres,
            sum(t["policy"].values()),
        )

    best = max(trials, key=rank)
    atomic_json(WORK / "calibration.json", trials)
    print("Selected", best["policy"], rank(best), flush=True)
    return best, dict(
        roofs=len(examples), ids=fingerprint([("Christchurch", c[0].id) for c in examples])
    )


def run(workers):
    weights, train = fit(workers)
    best, val = calibration(weights)
    # Content-address the weights so the old card can still serve during an atomic update.
    candidate = WORK / "fit.npz"
    write_atomic_npz(candidate, weights)
    sha = digest(candidate)
    weight_file = WEIGHTS.with_name(WEIGHTS.stem + "-" + sha[:16] + ".npz")
    if not weight_file.exists():
        candidate.replace(weight_file)
    if digest(weight_file) != sha:
        raise ValueError("Wrong weight file")
    atomic_json(
        model.REGISTRATION,
        dict(
            version=model.VERSION,
            features=model.FEATURES,
            code=digest(model.__file__),
            parent=digest(model.parent.REGISTRATION),
            weightsFile=weight_file.name,
            weights=sha,
            reserved=digest(src.MANIFEST),
            surveys=digest(historic.HEIGHTS),
            fitSource=digest(__file__),
            policy=best["policy"],
            training=train,
            validation={**val, "results": best["results"]},
        ),
    )
    print("Frozen", digest(model.REGISTRATION), train, "validation", val, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    run(parser.parse_args().workers)
