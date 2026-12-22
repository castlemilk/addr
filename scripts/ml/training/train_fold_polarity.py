"""Fit a valley-versus-crest verifier and grade supplied folds on previously unused Swiss roofs."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .. import roof_fold_polarity as model
from ..scene_training import atomic_json
from ..valley_branches import probabilities
from . import confirm_wing_guard as trial
from .prepare_parallel_folds import compressed, saved
from .train_valley_branches import export

OUT = trial.OUT
WORK = trial.roster.WORK
WEIGHTS = trial.model.CARD.with_name("roof-fold-polarity-v1.npz")
CARD = OUT / "polarity-fit.json"
RESERVED = OUT / "polarity-test-ids.json"
KINDS = ("ridge", "hip", "valley")


def selected(split):
    return list(trial.trial.development.jobs(split))


def inputs(uid, im, roof, g, truth):
    folds = [
        (k, q)
        for k in KINDS
        for q in truth.get(k, [])
        if np.linalg.norm(np.diff(q, axis=0)) * g >= 4
    ]
    return dict(
        id=uid,
        kinds=[k for k, _ in folds],
        x=model.features(im, roof, g, [q for _, q in folds]).tolist(),
    )


def reserve():
    import hashlib

    from shapely.geometry import Polygon

    used = set(trial.draws()) | set(trial.last.draws())
    used.update(uid for _, city, uid in trial.trial.drawings() if city == "Bern")
    for p in (trial.trial.OUT / "training.json", trial.trial.prior.OUT / "training.json"):
        used.update(
            uid
            for group in trial.trial.old.read(p)["roster"].values()
            for city, uid in group
            if city == "Bern"
        )
    roster = {}
    for tile in trial.TILES:
        # Use only identifiers and a footprint-area screen. Keep the fold classes closed.
        from shapely import union_all

        records = trial.trial.old.read(trial.DATA / (tile + ".roofs.json"))
        ids = [
            uid
            for uid, tri in records
            if uid not in used
            and 35 <= union_all([Polygon(np.asarray(p)[:, :2]) for p in tri]).area <= 1600
        ]
        roster[tile] = sorted(
            ids, key=lambda uid: hashlib.sha256(("polarity-test/" + uid).encode()).digest()
        )[:25]
    info = dict(
        tiles=roster, source=trial.digest(trial.MANIFEST), previous=trial.digest(trial.SEAL)
    )
    if RESERVED.exists() and trial.trial.old.read(RESERVED) != info:
        raise ValueError("Polarity reservation changed")
    if not RESERVED.exists():
        atomic_json(RESERVED, info)


def folder():
    return WORK / ("polarity-" + trial.digest(model.__file__)[:12])


def develop(arg):
    split, job, part = arg
    p = folder() / f"{split}-{job[0]}-{job[1]}-{part}.json.gz"
    if p.exists():
        return
    compressed(
        p,
        [
            inputs(uid, im, roof, g, truth)
            for uid, im, roof, g, truth, _ in trial.trial.development.development(job, split, part)
        ],
    )


def arrays(rows):
    x = []
    y = []
    ids = []
    for r in rows:
        x.extend(r["x"])
        y.extend(k == "valley" for k in r["kinds"])
        ids.extend([r["id"]] * len(r["x"]))
    return np.asarray(x, np.float32), np.asarray(y), np.asarray(ids)


def score(y, p, t):
    picked = p >= t
    return dict(
        valleys=int(y.sum()),
        otherFolds=int((~y).sum()),
        matched=int((picked & y).sum()),
        missed=int((~picked & y).sum()),
        falseValleys=int((picked & ~y).sum()),
    )


def fit():
    if (OUT / "polarity-test.json").exists():
        raise ValueError("Independent type test is open; train a new version")
    if not RESERVED.exists():
        raise ValueError("Reserve separate roofs before fitting")
    rows = {
        k: [
            r for s, j, p in selected(k) for r in saved(folder() / f"{s}-{j[0]}-{j[1]}-{p}.json.gz")
        ]
        for k in ("train", "validation")
    }
    x, y, uid = arrays(rows["train"])
    xv, yv, vid = arrays(rows["validation"])
    if set(uid) & set(vid) or (set(uid) | set(vid)) & {
        i for group in trial.trial.old.read(RESERVED)["tiles"].values() for i in group
    }:
        raise ValueError("Reused roof")
    with threadpool_limits(limits=1):
        est = HistGradientBoostingClassifier(
            max_leaf_nodes=12,
            max_iter=120,
            learning_rate=0.065,
            min_samples_leaf=16,
            l2_regularization=3,
            random_state=751,
            early_stopping=False,
        )
        est.fit(x, y, sample_weight=np.where(y, np.sqrt((~y).sum() / y.sum()), 1.0))
        w = export(est)
    p = probabilities(xv, w)
    best = (-1, -1)
    limit = 1.01
    for t in np.arange(0.10, 0.98, 0.01):
        metrics = score(yv, p, t)
        correct = metrics["matched"]
        wrong = metrics["falseValleys"]
        if correct < 3 or correct < 4 * wrong or len(set(vid[(p >= t) & yv])) < 3:
            continue
        if (correct, -wrong) > best:
            best = (correct, -wrong)
            limit = float(t)
    np.savez_compressed(WEIGHTS, **w)
    atomic_json(
        CARD,
        dict(
            code=trial.digest(model.__file__),
            weights=trial.digest(WEIGHTS),
            separateRoster=trial.digest(RESERVED),
            threshold=limit,
            minLengthM=4,
            train=dict(roofs=len(rows["train"]), folds=len(y), valleys=int(y.sum())),
            validation=dict(roofs=len(rows["validation"]), **score(yv, p, limit)),
            task="Identify valleys among supplied surveyed ridge, hip and valley lines at least 4 m long using aerial pixels and the footprint.",
        ),
    )
    print("Fitted polarity", trial.trial.old.read(CARD)["validation"], flush=True)


def grade(tile):
    info = trial.trial.old.read(CARD)
    if (
        info["code"] != trial.digest(model.__file__)
        or info["weights"] != trial.digest(WEIGHTS)
        or info["separateRoster"] != trial.digest(RESERVED)
    ):
        raise ValueError("Verifier or reserved roofs changed")
    keep = set(trial.trial.old.read(RESERVED)["tiles"][tile])
    spec = trial.trial.old.read(trial.MANIFEST)["tiles"][tile]
    w = dict(np.load(WEIGHTS, allow_pickle=False))
    rows = []
    for uid, im, roof, g, shift, tri in trial.trial.prior.data.labels.crests.registered_roofs(
        trial.DATA, tile, spec
    ):
        if uid not in keep:
            continue
        truth = trial.trial.prior.data.labels.swiss_lines(tri, g, shift)
        r = inputs(uid, im, roof, g, truth)
        p = probabilities(np.asarray(r["x"]), w) if r["x"] else np.array([])
        rows.append(
            dict(
                id=uid,
                **score(
                    np.asarray([k == "valley" for k in r["kinds"]], bool), p, info["threshold"]
                ),
            )
        )
    return rows


def evaluate(workers):
    with ProcessPoolExecutor(workers, initializer=trial.trial.development.init) as ex:
        rows = [r for b in ex.map(grade, trial.TILES) for r in b]
    required = {uid for group in trial.trial.old.read(RESERVED)["tiles"].values() for uid in group}
    from shapely import union_all
    from shapely.geometry import Polygon

    missing = required - {r["id"] for r in rows}
    excluded = {}
    for tile in trial.TILES:
        for uid, tri in trial.trial.old.read(trial.DATA / (tile + ".roofs.json")):
            if uid not in missing:
                continue
            footprint = union_all([Polygon(np.asarray(p)[:, :2]) for p in tri])
            if footprint.geom_type != "Polygon" or not footprint.is_valid:
                excluded[uid] = {
                    "tile": tile,
                    "reason": "No single valid roof polygon",
                    "geometry": footprint.geom_type,
                }
    if set(excluded) != missing or len(rows) + len(excluded) != len(required):
        raise ValueError("Unexplained difference from the frozen roster")
    metrics = {k: sum(r[k] for r in rows) for k in rows[0] if k != "id"}
    atomic_json(
        OUT / "polarity-test.json",
        dict(
            registration=trial.digest(CARD),
            reserved=len(required),
            excluded=excluded,
            roofs=len(rows),
            totals=metrics,
            rows=rows,
        ),
    )
    print("Independent fold-type check", len(rows), metrics, flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("stage", choices=("fit", "test"))
    arg.add_argument("--workers", type=int, default=8)
    args = arg.parse_args()
    if args.stage == "fit":
        reserve()
        with ProcessPoolExecutor(args.workers, initializer=trial.trial.development.init) as ex:
            list(ex.map(develop, [*selected("train"), *selected("validation")]))
        fit()
    else:
        evaluate(args.workers)
